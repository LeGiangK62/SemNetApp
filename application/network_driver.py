
# --------------------------------------------------------------------------------
# -- Copyright (c) 2025
# -- License : See license.txt for copying permission.
# -- --
# -- Project :
# -- Purpose :
# -- Author  : hoanglh
# --------------------------------------------------------------------------------

import socket, fcntl, struct
import pickle
import uuid
import math
import time
import threading
import os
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

class NetworkDriverEntity:
    """
    Improved network driver for sending/receiving data with chunking support.
    Features:
    - Reliable chunk transmission with retry mechanism
    - Thread-safe operations
    - Better error handling and logging
    - Graceful shutdown
    """
    
    # Constants
    MAX_CHUNK_SIZE = 65000  # Stay well below 65KB UDP limit
    CHUNK_DELAY = 0.6     # Delay between chunks (seconds)
    SOCKET_TIMEOUT = 2.0    # Socket timeout (seconds)
    RETRY_ATTEMPTS = 3      # Number of retry attempts for sending
    
    def __init__(
        self,
        tun_iface: str = None,
        src_addr: Tuple[str, int] = ("127.0.0.1", 9999),
        dst_addr: Tuple[str, int] = ("127.0.0.1", 9999),
        sim_mode: bool = True
    ):
        """
        Initialize the network driver entity.
        
        Args:
            tun_iface: Network interface name
            src_addr: Source address tuple (ip, port)
            dst_addr: Destination address tuple (ip, port)
            sim_mode: Simulation mode (bypasses interface check)
        """
        # Network
        # self.tun_iface = tun_iface
        # if self.tun_iface and not sim_mode:
        #     self.src_addr = get_ip_from_iface(self.tun_iface)
        # else:
        #     self.src_addr = src_addr

        self.src_addr = src_addr
        self.sim_mode = sim_mode
        
        self.sock: Optional[socket.socket] = None
        self.dst_addr = dst_addr

        ip_last = src_addr[0].split('.')[-1]   # take last octet
        self.tun_iface = f"oaitun_ue{ip_last}"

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
        
        # Statistics
        self.stats = {
            'sent_messages': 0,
            'received_messages': 0,
            'sent_bytes': 0,
            'received_bytes': 0,
            'errors': 0
        }

    def init_connection(self) -> bool:
        """Initialize network connection"""
        try:
            # Create UDP socket
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.settimeout(self.SOCKET_TIMEOUT)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8*1024*1024)  # Set receive buffer to 1MB
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8*1024*1024)  # Set receive buffer to 1MB

            # Bind to source address
            self.sock.bind(self.src_addr)

            logger.info(f"Socket bound to {self.src_addr}")
            return True

        except Exception as e:
            logger.error(f"Failed to initialize connection: {e}")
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
        """
        Add data to send queue.
        
        Args:
            data: Any pickleable Python object
            
        Returns:
            bool: Success status
        """
        try:
            self.send_queue.put(data, timeout=1)
            logger.info("Data queued for sending")
            return True
        except Exception as e:
            logger.error(f"Failed to queue data: {e}")
            return False

    def receive_data(self, timeout: float = 1) -> Optional[Any]:
        """
        Get data from receive queue.
        
        Args:
            timeout: Maximum time to wait for data
            
        Returns:
            Received data or None if timeout
        """
        try:
            return self.receive_queue.get(timeout=timeout)
        except Empty:
            return None

    def _send_worker(self):
        """Worker thread for sending data"""
        logger.info("Send worker started")
        
        while self.running:
            try:
                # Get data from queue (non-blocking with timeout)
                data = self.send_queue.get(timeout=0.5)
                
                # Serialize
                payload = pickle.dumps(data)
                payload_size = len(payload)
                
                # Generate unique message ID
                message_id = str(uuid.uuid4())[:8]  # Shorter ID
                total_chunks = math.ceil(payload_size / self.MAX_CHUNK_SIZE)
                
                logger.info(f"Sending message {message_id}: {payload_size} bytes in {total_chunks} chunks")
                
                # Send chunks with retry logic
                success = True
                for seq_num in range(total_chunks):
                    start = seq_num * self.MAX_CHUNK_SIZE
                    end = min(start + self.MAX_CHUNK_SIZE, payload_size)
                    chunk = payload[start:end]
                    
                    # Create packet with header
                    header = ChunkHeader(message_id, seq_num, total_chunks)
                    packet = header.to_bytes() + chunk
                    
                    # Try sending with retries
                    sent = False
                    for attempt in range(self.RETRY_ATTEMPTS):
                        try:
                            self.sock.sendto(packet, self.dst_addr)
                            sent = True
                            break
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
                        logger.info(f"Message {message_id} sent successfully")
                    else:
                        self.stats['errors'] += 1
                        
            except Empty:
                continue
            except Exception as e:
                logger.error(f"Send worker error: {e}")
                with self._lock:
                    self.stats['errors'] += 1
        
        logger.info("Send worker stopped")

    def _receive_worker(self):
        """Worker thread for receiving data - FIXED VERSION"""
        logger.info("Receive worker started")
        
        while self.running:
            try:
                if not self.sock:
                    time.sleep(0.1)
                    continue
                
                # Receive packet
                packet, addr = self.sock.recvfrom(65535)
                
                # Parse header and chunk
                header, chunk = ChunkHeader.from_bytes(packet)
                
                # FIXED: Initialize buffer for new message_id if it doesn't exist
                with self._lock:  # Protect buffer operations
                    if header.message_id not in self.receive_buffers:
                        self.receive_buffers[header.message_id] = {}
                        self.receive_sizes[header.message_id] = header.total_chunks
                        logger.debug(f"Initialized buffer for message {header.message_id} expecting {header.total_chunks} chunks")
                    
                    # Store chunk
                    self.receive_buffers[header.message_id][header.seq_num] = chunk
                
                logger.info(f"Received packet from: {addr}, chunk {header.seq_num + 1}/{header.total_chunks} "
                           f"for message {header.message_id}")
                
                with self._lock:
                    received_chunks = len(self.receive_buffers[header.message_id])
                    expected_chunks = self.receive_sizes[header.message_id]
                    
                    logger.info(f"Message {header.message_id}: {received_chunks}/{expected_chunks} chunks received")
                    
                    if received_chunks == expected_chunks:
                        logger.info(f"Message {header.message_id} is complete, reassembling...")
                        
                        # Reassemble payload in correct order
                        try:
                            chunks = []
                            for i in range(expected_chunks):
                                if i not in self.receive_buffers[header.message_id]:
                                    raise KeyError(f"Missing chunk {i} for message {header.message_id}")
                                chunks.append(self.receive_buffers[header.message_id][i])
                            
                            full_payload = b"".join(chunks)
                            
                            # Deserialize and queue
                            try:
                                data = pickle.loads(full_payload)
                                self.receive_queue.put(data)
                                
                                # Update statistics
                                self.stats['received_messages'] += 1
                                self.stats['received_bytes'] += len(full_payload)
                                
                                logger.info(f"Message {header.message_id} received and reassembled "
                                          f"({len(full_payload)} bytes)")
                                
                            except Exception as e:
                                logger.error(f"Failed to deserialize payload for message {header.message_id}: {e}")
                                self.stats['errors'] += 1
                            
                        except KeyError as e:
                            logger.error(f"Missing chunks for message {header.message_id}: {e}")
                            self.stats['errors'] += 1
                        
                        finally:
                            # FIXED: Always cleanup buffers for completed/failed messages
                            if header.message_id in self.receive_buffers:
                                del self.receive_buffers[header.message_id]
                            if header.message_id in self.receive_sizes:
                                del self.receive_sizes[header.message_id]
                    
            except socket.timeout:
                continue
            except Exception as e:
                if self.running:  # Only log if not shutting down
                    logger.error(f"Receive worker error: {e}")
                    with self._lock:
                        self.stats['errors'] += 1
        
        logger.info("Receive worker stopped")

    def print_stats(self):
        """Print current statistics"""
        with self._lock:
            logger.info("=== Statistics ===")
            for key, value in self.stats.items():
                logger.info(f"  {key}: {value}")
            logger.info("==================")

    def start(self):
        """
        Start the network driver.
        """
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
        
        logger.info(f"Network driver started ")
        return True

    def stop(self, timeout: float = 5.0):
        """
        Stop the network driver gracefully.
        
        Args:
            timeout: Maximum time to wait for threads to stop
        """
        if not self.running:
            return
        
        logger.info("Stopping network driver...")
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
        
        logger.info("Network driver stopped")

    def wait(self):
        """Wait for all threads to complete (blocking)"""
        try:
            for thread in self.threads.values():
                if thread.is_alive():
                    thread.join()
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
            self.stop()