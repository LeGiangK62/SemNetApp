# --------------------------------------------------------------------------------
# -- Copyright (c) 2025
# -- License : See license.txt for copying permission.
# -- --
# -- Project :
# -- Purpose : Network driver with MTU handling and OAI TUN interface support
# -- Author  : hoanglh
# --------------------------------------------------------------------------------
import socket, fcntl, struct
import pickle
import uuid
import math
import time
import threading
import os
import subprocess
from collections import defaultdict
from typing import Any, Optional, Tuple, Dict
from dataclasses import dataclass
import logging
from queue import Queue, Empty

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

@dataclass
class ChunkHeader:
    """Data structure for chunk headers"""
    message_id: str
    seq_num: int
    total_chunks: int
    
    def to_bytes(self) -> bytes:
        """Serialize header to bytes"""
        return f"{self.message_id}:{self.seq_num}:{self.total_chunks}|".encode()
    
    @classmethod
    def from_bytes(cls, data: bytes) -> Tuple['ChunkHeader', bytes]:
        """Deserialize header from bytes"""
        header_bytes, chunk = data.split(b"|", 1)
        parts = header_bytes.decode().split(":")
        return cls(
            message_id=parts[0],
            seq_num=int(parts[1]),
            total_chunks=int(parts[2])
        ), chunk

def get_ip_from_iface(iface: str) -> str:
    """Get IP address from network interface"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    return socket.inet_ntoa(
        fcntl.ioctl(
            s.fileno(),
            0x8915,  # SIOCGIFADDR
            struct.pack('256s', iface[:15].encode('utf-8'))
        )[20:24]
    )

def get_interface_mtu(iface: str) -> int:
    """Get MTU of network interface"""
    try:
        # Method 1: Use ioctl
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        mtu = struct.unpack('I', fcntl.ioctl(
            s.fileno(),
            0x8921,  # SIOCGIFMTU
            struct.pack('256s', iface[:15].encode('utf-8'))
        )[16:20])[0]
        s.close()
        return mtu
    except:
        try:
            # Method 2: Parse /sys filesystem
            with open(f'/sys/class/net/{iface}/mtu', 'r') as f:
                return int(f.read().strip())
        except:
            # Method 3: Use ip command
            try:
                result = subprocess.run(
                    ['ip', 'link', 'show', iface],
                    capture_output=True,
                    text=True
                )
                for line in result.stdout.split('\n'):
                    if 'mtu' in line:
                        parts = line.split()
                        idx = parts.index('mtu')
                        return int(parts[idx + 1])
            except:
                pass
        
        logger.warning(f"Could not determine MTU for {iface}, using default 1500")
        return 1500

class NetworkDriverEntity:
    """
    Improved network driver for sending/receiving data with proper MTU handling and OAI TUN interface support.
    Features:
    - MTU-aware chunk sizing to prevent IP fragmentation
    - Enhanced socket buffer sizes
    - Better error handling for TUN interfaces
    - Fragment timeout handling
    - OAI TUN interface integration with routing setup
    """
    
    # Base constants
    DEFAULT_MTU = 1500
    HEADER_OVERHEAD = 100    # Estimate for IP + UDP + our headers
    CHUNK_DELAY = 0.01       # Delay between chunks (seconds)
    SOCKET_TIMEOUT = 5.0     # Increased timeout for fragment reassembly
    RETRY_ATTEMPTS = 3       # Number of retry attempts for sending
    
    # Socket buffer sizes (increased for better performance)
    SOCKET_RECV_BUFFER = 2 * 1024 * 1024  # 2MB
    SOCKET_SEND_BUFFER = 2 * 1024 * 1024  # 2MB
    
    def __init__(
        self,
        tun_iface: str = None,
        src_addr: Tuple[str, int] = ("127.0.0.1", 9998),
        dst_addr: Tuple[str, int] = ("127.0.0.1", 9999),
        sim_mode: bool = True,
        custom_mtu: int = None,
        oai_mode: bool = False  # Enable OAI-specific optimizations
    ):
        """
        Initialize the network driver entity.
        
        Args:
            tun_iface: Network interface name
            src_addr: Source address tuple (ip, port)
            dst_addr: Destination address tuple (ip, port)
            sim_mode: Simulation mode (bypasses interface check)
            custom_mtu: Custom MTU override
            oai_mode: Enable OAI TUN interface specific optimizations
        """
        self.src_addr = src_addr
        self.dst_addr = dst_addr
        self.sim_mode = sim_mode
        self.oai_mode = oai_mode
        
        # Determine interface and MTU
        ip_last = src_addr[0].split('.')[-1]
        self.tun_iface = tun_iface or f"oaitun_ue{ip_last}"
        
        # Get MTU and calculate max chunk size
        if custom_mtu:
            self.mtu = custom_mtu
        elif not sim_mode:
            self.mtu = get_interface_mtu(self.tun_iface)
        else:
            self.mtu = self.DEFAULT_MTU
        
        # Calculate safe chunk size - use conservative size for OAI mode
        if oai_mode:
            self.MAX_CHUNK_SIZE = 1200  # Conservative size for OAI TUN interfaces
            logger.info("OAI mode enabled - using conservative chunk size")
        else:
            self.MAX_CHUNK_SIZE = self.mtu - self.HEADER_OVERHEAD
            
        logger.info(f"Interface: {self.tun_iface}, MTU: {self.mtu}, Max chunk: {self.MAX_CHUNK_SIZE}")
        logger.info(f"OAI mode: {'ENABLED' if oai_mode else 'DISABLED'}")
        
        self.sock: Optional[socket.socket] = None
        
        # Data queues (thread-safe)
        self.send_queue: Queue = Queue()
        self.receive_queue: Queue = Queue()
        
        # Thread control
        self.running = False
        self.threads: Dict[str, threading.Thread] = {}
        self._lock = threading.Lock()
        
        # Receive buffer for chunk reassembly
        self.receive_buffers: Dict[str, Dict[int, bytes]] = defaultdict(dict)
        self.receive_sizes: Dict[str, int] = {}
        self.receive_timestamps: Dict[str, float] = {}  # Track message start times
        
        # Statistics
        self.stats = {
            'sent_messages': 0,
            'received_messages': 0,
            'sent_bytes': 0,
            'received_bytes': 0,
            'errors': 0,
            'fragments_received': 0,
            'timeouts': 0
        }

    def setup_oai_tun_routing(self) -> bool:
        """Setup OAI TUN interface routing for proper packet delivery"""
        logger.info(f"Setting up OAI TUN routing for {self.tun_iface}")
        
        commands = [
            # Ensure interface is up
            f"ip link set {self.tun_iface} up",
            
            # Add IP if not present (usually OAI does this, but check)
            f"ip addr show {self.tun_iface} | grep -q {self.src_addr[0]} || ip addr add {self.src_addr[0]}/24 dev {self.tun_iface}",
            
            # Add specific route for remote IP through TUN interface
            f"ip route add {self.dst_addr[0]}/32 dev {self.tun_iface} 2>/dev/null || true",
            
            # Enable IP forwarding (important for TUN interfaces)
            f"echo 1 > /proc/sys/net/ipv4/ip_forward",
            
            # Add iptables rule to ensure packets can reach local applications
            f"iptables -I INPUT -i {self.tun_iface} -p udp --dport {self.src_addr[1]} -j ACCEPT 2>/dev/null || true",
            
            # Enable local delivery for TUN interface  
            f"echo 1 > /proc/sys/net/ipv4/conf/{self.tun_iface}/accept_local 2>/dev/null || true",
            
            # Enable route local net (helps with TUN interface packet delivery)
            f"echo 1 > /proc/sys/net/ipv4/conf/{self.tun_iface}/route_localnet 2>/dev/null || true",
        ]
        
        success = True
        for cmd in commands:
            try:
                result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
                if result.returncode != 0 and "|| true" not in cmd:
                    logger.warning(f"Command failed: {cmd}")
                    logger.warning(f"Error: {result.stderr}")
                    success = False
                else:
                    logger.debug(f"✅ {cmd}")
            except Exception as e:
                logger.warning(f"Failed to run: {cmd} - {e}")
                success = False
        
        return success

    def configure_oai_socket(self) -> bool:
        """Configure socket with OAI-specific options"""
        try:
            # Standard options
            self.sock.settimeout(10.0 if self.oai_mode else self.SOCKET_TIMEOUT)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            
            # CRITICAL for OAI: Allow multiple sockets to bind to same port
            if self.oai_mode:
                self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
                logger.info("OAI mode: SO_REUSEPORT enabled")
            
            # Increase buffer sizes
            buffer_size = 4*1024*1024 if self.oai_mode else self.SOCKET_RECV_BUFFER
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, buffer_size)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, buffer_size)
            
            # Enable broadcast (might help with some routing issues)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            
            # Try additional options for TUN interface compatibility
            if self.oai_mode:
                try:
                    self.sock.setsockopt(socket.IPPROTO_IP, socket.IP_FREEBIND, 1)
                    logger.debug("IP_FREEBIND enabled for OAI mode")
                except:
                    pass  # Not critical if not supported
                    
            # The critical part: bind to TUN device
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, self.tun_iface.encode())
            mode_str = "OAI TUN" if self.oai_mode else "TUN"
            logger.info(f"✅ Socket bound to {mode_str} device {self.tun_iface}")
            
            # Set don't fragment flag (let our chunking handle fragmentation)
            try:
                self.sock.setsockopt(socket.IPPROTO_IP, socket.IP_MTU_DISCOVER, socket.IP_PMTUDISC_DO)
                logger.debug("Don't Fragment flag set")
            except:
                logger.debug("Could not set DF flag")
            
            return True
            
        except Exception as e:
            logger.error(f"❌ Failed to configure socket: {e}")
            return False

    def detect_interface(self) -> bool:
        """Check if TUN interface exists in system"""
        if self.sim_mode:
            mode_str = "OAI simulation" if self.oai_mode else "simulation"
            logger.info(f"{mode_str} mode: bypassing interface check for {self.tun_iface}")
            return True
            
        exists = os.path.exists(f"/sys/class/net/{self.tun_iface}")
        if exists:
            logger.info(f"Found interface: {self.tun_iface}")
            # Log interface details
            try:
                mtu = get_interface_mtu(self.tun_iface)
                logger.info(f"Interface {self.tun_iface} MTU: {mtu}")
            except Exception as e:
                logger.warning(f"Could not read MTU: {e}")
        else:
            mode_str = "OAI TUN" if self.oai_mode else "TUN"
            logger.warning(f"{mode_str} interface not found: {self.tun_iface}")
            if self.oai_mode:
                logger.warning("Make sure OAI UE is running and has created the TUN interface")
        return exists

    def init_connection(self) -> bool:
        """Initialize network connection with enhanced socket options and OAI support"""
        try:
            mode_str = "OAI TUN" if self.oai_mode else "standard"
            logger.info(f"Initializing {mode_str} connection...")
            
            # Create UDP socket
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            
            # For non-simulation mode, setup TUN interface
            if not self.sim_mode:
                # Check if interface exists before binding
                if not self.detect_interface():
                    raise Exception(f"Interface {self.tun_iface} not found")
                
                # Setup OAI TUN routing if in OAI mode
                if self.oai_mode:
                    if not self.setup_oai_tun_routing():
                        logger.warning("⚠️  Some OAI routing setup commands failed, continuing anyway...")
                
                # Configure socket for TUN interface
                if not self.configure_oai_socket():
                    return False
                    
            else:
                # Simulation mode - basic configuration
                self.sock.settimeout(self.SOCKET_TIMEOUT)
                self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                
                # Increase buffer sizes
                self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self.SOCKET_RECV_BUFFER)
                self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, self.SOCKET_SEND_BUFFER)

            # Bind to source address
            self.sock.bind(self.src_addr)
            logger.info(f"Socket bound to {self.src_addr}")
            
            # Log actual buffer sizes
            recv_buf = self.sock.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
            send_buf = self.sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
            logger.info(f"Socket buffers - RX: {recv_buf}, TX: {send_buf}")
            
            if self.oai_mode and not self.sim_mode:
                logger.info("✅ OAI TUN interface setup complete!")
                logger.info(f"   Traffic will flow: {self.dst_addr} -> OAI stack -> {self.tun_iface} -> socket({self.src_addr})")
            
            return True

        except Exception as e:
            error_context = "OAI connection" if self.oai_mode else "connection"
            logger.error(f"Failed to initialize {error_context}: {e}")
            if self.sock:
                self.sock.close()
                self.sock = None
            return False

    def close_connection(self):
        """Close network connection"""
        if self.sock:
            try:
                self.sock.close()
                logger.info("Socket closed")
            except Exception as e:
                logger.error(f"Error closing socket: {e}")
            finally:
                self.sock = None

    def send_data(self, data: Any) -> bool:
        """Add data to send queue."""
        try:
            self.send_queue.put(data, timeout=1)
            context = "OAI queue" if self.oai_mode else "queue"
            logger.info(f"Data queued for sending via {context}")
            return True
        except Exception as e:
            logger.error(f"Failed to queue data: {e}")
            return False

    def receive_data(self, timeout: float = 1) -> Optional[Any]:
        """Get data from receive queue."""
        try:
            return self.receive_queue.get(timeout=timeout)
        except Empty:
            return None

    def _cleanup_old_messages(self, max_age: float = 30.0):
        """Clean up incomplete messages that are too old"""
        current_time = time.time()
        to_remove = []
        
        for msg_id, start_time in self.receive_timestamps.items():
            if current_time - start_time > max_age:
                to_remove.append(msg_id)
        
        for msg_id in to_remove:
            logger.warning(f"Cleaning up old incomplete message: {msg_id}")
            self.receive_buffers.pop(msg_id, None)
            self.receive_sizes.pop(msg_id, None)
            self.receive_timestamps.pop(msg_id, None)
            with self._lock:
                self.stats['timeouts'] += 1

    def _send_worker(self):
        """Worker thread for sending data"""
        context = "OAI send" if self.oai_mode else "Send"
        logger.info(f"{context} worker started")
        
        while self.running:
            try:
                # Get data from queue (non-blocking with timeout)
                data = self.send_queue.get(timeout=0.5)
                
                # Serialize
                payload = pickle.dumps(data)
                payload_size = len(payload)
                
                # Generate unique message ID
                message_id = str(uuid.uuid4())[:8]
                total_chunks = math.ceil(payload_size / self.MAX_CHUNK_SIZE)
                
                context_str = "via OAI TUN" if self.oai_mode else ""
                logger.info(f"Sending message {message_id} {context_str}: {payload_size} bytes in {total_chunks} chunks "
                           f"(chunk size: {self.MAX_CHUNK_SIZE})")
                
                # Send chunks with retry logic
                success = True
                for seq_num in range(total_chunks):
                    start = seq_num * self.MAX_CHUNK_SIZE
                    end = min(start + self.MAX_CHUNK_SIZE, payload_size)
                    chunk = payload[start:end]
                    
                    # Create packet with header
                    header = ChunkHeader(message_id, seq_num, total_chunks)
                    packet = header.to_bytes() + chunk
                    
                    # Check packet size
                    if len(packet) > self.MAX_CHUNK_SIZE + 50:  # 50 bytes header buffer
                        logger.warning(f"Packet size {len(packet)} may exceed MTU")
                    
                    # Try sending with retries
                    sent = False
                    for attempt in range(self.RETRY_ATTEMPTS):
                        try:
                            bytes_sent = self.sock.sendto(packet, self.dst_addr)
                            if bytes_sent == len(packet):
                                sent = True
                                break
                            else:
                                logger.warning(f"Partial send: {bytes_sent}/{len(packet)} bytes")
                        except Exception as e:
                            logger.warning(f"Send attempt {attempt + 1} failed: {e}")
                            time.sleep(0.1 * (attempt + 1))  # Exponential backoff
                    
                    if not sent:
                        logger.error(f"Failed to send chunk {seq_num}/{total_chunks}")
                        success = False
                        break
                    
                    # Small delay between chunks
                    if seq_num < total_chunks - 1:
                        time.sleep(self.CHUNK_DELAY)
                
                # Update statistics
                with self._lock:
                    if success:
                        self.stats['sent_messages'] += 1
                        self.stats['sent_bytes'] += payload_size
                        success_context = "through OAI stack" if self.oai_mode else "successfully"
                        logger.info(f"Message {message_id} sent {success_context}")
                    else:
                        self.stats['errors'] += 1
                        
            except Empty:
                continue
            except Exception as e:
                logger.error(f"Send worker error: {e}")
                with self._lock:
                    self.stats['errors'] += 1
        
        logger.info(f"{context} worker stopped")

    def _receive_worker(self):
        """Worker thread for receiving data"""
        context = "OAI receive" if self.oai_mode else "Receive"
        logger.info(f"{context} worker started")
        
        while self.running:
            try:
                if not self.sock:
                    time.sleep(0.1)
                    continue
                
                # Clean up old incomplete messages periodically
                if int(time.time()) % 10 == 0:  # Every 10 seconds
                    self._cleanup_old_messages()
                
                # Receive packet
                packet, addr = self.sock.recvfrom(65535)
                
                context_str = "from OAI TUN" if self.oai_mode else ""
                logger.info(f"Received {len(packet)} bytes {context_str} from {addr}")
                
                with self._lock:
                    self.stats['fragments_received'] += 1
                
                # Parse header and chunk
                try:
                    header, chunk = ChunkHeader.from_bytes(packet)
                except Exception as e:
                    logger.error(f"Failed to parse header: {e}")
                    continue
                
                # Track message timing
                if header.message_id not in self.receive_timestamps:
                    self.receive_timestamps[header.message_id] = time.time()
                
                # Store chunk
                self.receive_buffers[header.message_id][header.seq_num] = chunk
                self.receive_sizes[header.message_id] = header.total_chunks
                
                logger.debug(f"Received chunk {header.seq_num + 1}/{header.total_chunks} "
                           f"for message {header.message_id}")
                
                # Check if message is complete
                if len(self.receive_buffers[header.message_id]) == header.total_chunks:
                    # Reassemble payload
                    chunks = [self.receive_buffers[header.message_id][i] 
                             for i in range(header.total_chunks)]
                    full_payload = b"".join(chunks)
                    
                    # Deserialize and queue
                    try:
                        data = pickle.loads(full_payload)
                        self.receive_queue.put(data)
                        
                        # Update statistics
                        with self._lock:
                            self.stats['received_messages'] += 1
                            self.stats['received_bytes'] += len(full_payload)
                        
                        success_context = "via OAI stack" if self.oai_mode else "and reassembled"
                        logger.info(f"Message {header.message_id} received {success_context} "
                                  f"({len(full_payload)} bytes)")
                        
                    except Exception as e:
                        logger.error(f"Failed to deserialize payload: {e}")
                        with self._lock:
                            self.stats['errors'] += 1
                    
                    # Cleanup buffers
                    del self.receive_buffers[header.message_id]
                    del self.receive_sizes[header.message_id]
                    del self.receive_timestamps[header.message_id]
                    
            except socket.timeout:
                logger.debug(f"Socket timeout after {self.sock.gettimeout()} seconds")
                continue
            except Exception as e:
                if self.running:  # Only log if not shutting down
                    logger.error(f"Receive worker error: {e}")
                    with self._lock:
                        self.stats['errors'] += 1
        
        logger.info(f"{context} worker stopped")

    def print_stats(self):
        """Print current statistics"""
        with self._lock:
            mode_str = "OAI " if self.oai_mode else ""
            logger.info(f"=== {mode_str}Statistics ===")
            logger.info(f"  Interface: {self.tun_iface} (MTU: {self.mtu})")
            logger.info(f"  Max chunk size: {self.MAX_CHUNK_SIZE}")
            logger.info(f"  OAI mode: {'ENABLED' if self.oai_mode else 'DISABLED'}")
            for key, value in self.stats.items():
                logger.info(f"  {key}: {value}")
            logger.info("=" * (len(f"{mode_str}Statistics") + 6))

    def start(self):
        """Start the network driver."""
        if self.running:
            logger.warning("Already running")
            return False
        
        # Initialize connection
        if not self.init_connection():
            logger.error("Failed to initialize connection")
            return False
        
        self.running = True
        
        # Start worker threads
        self.threads['send'] = threading.Thread(target=self._send_worker, name="SendWorker")
        self.threads['receive'] = threading.Thread(target=self._receive_worker, name="ReceiveWorker")
        
        for thread in self.threads.values():
            thread.start()
        
        context = "OAI network" if self.oai_mode else "Network"
        logger.info(f"{context} driver started")
        return True

    def stop(self, timeout: float = 5.0):
        """Stop the network driver gracefully."""
        if not self.running:
            return
        
        context = "OAI network" if self.oai_mode else "network"
        logger.info(f"Stopping {context} driver...")
        self.running = False
        
        # Wait for threads to finish
        for name, thread in self.threads.items():
            if thread.is_alive():
                thread.join(timeout=timeout)
                if thread.is_alive():
                    logger.warning(f"Thread {name} did not stop gracefully")
        
        # Close connection
        self.close_connection()
        
        # Print final statistics
        self.print_stats()
        
        logger.info(f"{context.capitalize()} driver stopped")

    def wait(self):
        """Wait for all threads to complete (blocking)"""
        try:
            for thread in self.threads.values():
                if thread.is_alive():
                    thread.join()
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
            self.stop()


# Test functions
def test_oai_driver():
    """Test the driver with OAI mode enabled"""
    print("Testing Network Driver with OAI TUN Interface Support")
    print("=====================================================")
    
    # Create driver instance with OAI mode enabled
    driver = NetworkDriverEntity(
        src_addr=("10.0.1.2", 9998),
        dst_addr=("10.0.1.1", 9999),
        sim_mode=False,  # Use real TUN interface
        oai_mode=True   # Enable OAI-specific optimizations
    )
    
    # Start driver
    if not driver.start():
        print("❌ Failed to start OAI driver")
        return
    
    print("✅ OAI driver started - traffic will flow through OAI stack!")
    
    try:
        # Test sequence with OAI-specific data
        test_data = [
            "Hello OAI TUN Interface!",
            {"oai_test": True, "message": "test_dict", "number": 42},
            b"Binary data through OAI stack",
            list(range(50)),  # Moderate size to test chunking through OAI
        ]
        
        print("\n🧪 Starting OAI automatic test sequence...")
        
        for i, data in enumerate(test_data, 1):
            print(f"\n--- OAI Test {i}/{len(test_data)} ---")
            print(f"📤 Sending through OAI stack: {type(data).__name__} ({len(str(data))} chars)")
            
            # Send data through OAI TUN interface
            if driver.send_data(data):
                print("✅ Data sent through OAI TUN interface")
                
                # Wait for response with timeout
                print("🔍 Waiting for response through OAI...")
                received = driver.receive_data(timeout=15.0)  # Longer timeout for OAI
                
                if received:
                    print(f"✅ OAI Test {i} PASSED - Received through OAI stack!")
                    if received == data:
                        print("🎉 Data matches perfectly through OAI!")
                    else:
                        print("⚠️  Data content differs (but OAI delivery works)")
                else:
                    print(f"❌ OAI Test {i} FAILED - No response through OAI stack")
            else:
                print(f"❌ OAI Test {i} FAILED - Could not send through OAI")
            
            time.sleep(3)  # Longer pause for OAI processing
        
        # Final statistics
        print("\n📊 Final OAI Test Results:")
        print("=" * 40)
        driver.print_stats()
        
        # Keep listening for additional OAI traffic
        print("\n🔄 Listening for additional OAI traffic (15 seconds)...")
        start_time = time.time()
        while time.time() - start_time < 15:
            data = driver.receive_data(timeout=1.0)
            if data:
                print(f"📥 Extra OAI data received: {type(data).__name__}")
        
    except KeyboardInterrupt:
        print("\n🛑 OAI test interrupted by user")
    except Exception as e:
        print(f"\n❌ OAI test error: {e}")
    finally:
        print("\n🛑 Stopping OAI driver...")
        driver.stop()
        print("✅ OAI test completed")

def test_standard_driver():
    """Test the driver in standard mode (non-OAI)"""
    print("Testing Network Driver in Standard Mode")
    print("======================================")
    
    # Create driver instance without OAI mode
    driver = NetworkDriverEntity(
        src_addr=("10.0.1.2", 9998),
        dst_addr=("10.0.1.1", 9999),
        sim_mode=False,  # Use real TUN interface
        oai_mode=False  # Standard mode
    )
    
    if not driver.start():
        print("❌ Failed to start standard driver")
        return
    
    print("✅ Standard driver started")
    print("🔍 Waiting for data... (Press Ctrl+C to stop)")
    
    try:
        packet_count = 0
        while True:
            data = driver.receive_data(timeout=5.0)
            if data:
                packet_count += 1
                print(f"📥 Packet #{packet_count}: {type(data).__name__} - {str(data)[:100]}")
            else:
                print("⏰ No data in 5 seconds, still waiting...")
                
    except KeyboardInterrupt:
        print(f"\n🛑 Stopped. Received {packet_count} packets total")
    finally:
        driver.stop()

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        mode = sys.argv[1].lower()
        if mode == "oai":
            test_oai_driver()
        elif mode == "standard":
            test_standard_driver()
        else:
            print("Usage: python network_driver.py [oai|standard]")
            print("  oai      - Test with OAI TUN interface mode")
            print("  standard - Test with standard TUN interface mode")
            print("  (no args) - Default OAI mode test")
    else:
        test_oai_driver()  # Default to OAI mode