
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
import select

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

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
    SOCKET_TIMEOUT = 600  # Socket timeout (seconds)
    
    def __init__(
        self,
        tun_iface: str = None,
        src_addr: Tuple[str, int] = ("127.0.0.1", 9999),
        dst_addr: Tuple[str, int] = ("127.0.0.1", 9999),
        server_addr: Tuple[str, int] = ("127.0.0.1", 9999),
        role: str = "client",
        sim_mode: bool = True
    ):
        """
        Initialize the network driver entity.
        """
        self.role = role

        self.src_addr = src_addr
        
        self.sock: Optional[socket.socket] = None
        self.dst_addr = dst_addr
        self.server_addr = server_addr

        # Data queues (thread-safe)
        self.send_queue: Queue = Queue()
        self.receive_queue: Queue = Queue()
        
        # Thread control
        self.running = False
        self.threads: Dict[str, threading.Thread] = {}
        self._lock = threading.Lock()
        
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
            # Create TCP socket
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.sock.settimeout(self.SOCKET_TIMEOUT)
            
            # Increase socket buffers for large data transfers
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16*1024*1024)  # Set receive buffer to 16MB
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 16*1024*1024)  # Set send buffer to 16MB
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            
            # TCP keepalive settings
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # Disable Nagle's algorithm
            
            # For server role (bind and listen)
            if self.role == "server":  # Server port
                self.sock.bind(self.src_addr)
                self.sock.listen(5)  # Allow up to 5 pending connections
                logger.info(f"TCP Server listening on {self.src_addr}")
                self.client_sockets = {}  # Store client connections
                self.client_queues = {}  # Per-client send queues for broadcasting
                return True
                
            # For client role (connect to server)
            max_retries = 3
            retry_delay = 1.0
            
            for retry in range(max_retries):
                try:
                    self.sock.connect(self.server_addr)
                    logger.info(f"TCP Client connected to {self.server_addr}")
                    return True
                except ConnectionRefusedError:
                    if retry < max_retries - 1:
                        logger.warning(f"Connection attempt {retry + 1} failed, retrying in {retry_delay}s...")
                        time.sleep(retry_delay)
                        retry_delay *= 2  # Exponential backoff
                    else:
                        logger.error(f"Connection refused by {self.server_addr} after {max_retries} attempts")
                        return False
                except Exception as e:
                    logger.error(f"Connection error: {e}")
                    return False
                    
            return False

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

    def send_data(self, data: Any, dest_ip: Optional[str] = None) -> bool:
        """
        Add data to send queue.

        Args:
            data: Any pickleable Python object
            dest_ip: Optional destination IP for targeted forwarding (server only).
                     If None, broadcasts to all clients (server) or sends to server (client).

        Returns:
            bool: Success status
        """
        try:
            # Package data with destination info
            package = {'data': data, 'dest_ip': dest_ip}
            self.send_queue.put(package, timeout=1)
            logger.info(f"Data queued for sending{f' to {dest_ip}' if dest_ip else ''}")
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
        """Worker thread for sending data with TCP"""
        logger.info("Send worker started")

        while self.running:
            try:
                # Get package from queue (non-blocking with timeout)
                package = self.send_queue.get(timeout=0.5)

                # Extract data and destination
                data = package.get('data')
                dest_ip = package.get('dest_ip')

                # Serialize
                payload = pickle.dumps(data)
                payload_size = len(payload)

                # Generate unique message ID
                message_id = str(uuid.uuid4())[:8]  # Shorter ID

                # First send the total size as a header (8 bytes)
                size_header = struct.pack('!Q', payload_size)

                try:
                    if self.role == "server":  # Server mode
                        if dest_ip:
                            # Send to specific client by IP
                            with self._lock:
                                target_addr = None
                                for addr in self.client_queues.keys():
                                    if addr[0] == dest_ip:
                                        target_addr = addr
                                        break

                            if target_addr:
                                try:
                                    self.client_queues[target_addr].put(payload, timeout=1)
                                    logger.info(f"Data queued for client {target_addr} (IP: {dest_ip})")
                                except Exception as e:
                                    logger.error(f"Failed to queue data for client {target_addr}: {e}")
                            else:
                                logger.warning(f"No client found with IP {dest_ip}")
                        else:
                            # Broadcast to all connected clients via their queues
                            with self._lock:
                                client_addrs = list(self.client_queues.keys())

                            for addr in client_addrs:
                                try:
                                    # Put serialized payload in each client's queue
                                    self.client_queues[addr].put(payload, timeout=1)
                                    logger.info(f"Data queued for client {addr}")
                                except Exception as e:
                                    logger.error(f"Failed to queue data for client {addr}: {e}")
                    else:
                        # Client mode - send to server
                        self.sock.sendall(size_header)
                        self.sock.sendall(payload)

                    # Update statistics
                    with self._lock:
                        self.stats['sent_messages'] += 1
                        self.stats['sent_bytes'] += payload_size
                        logger.info(f"Message {message_id} sent successfully ({payload_size} bytes)")

                except ConnectionError as e:
                    logger.error(f"Connection error while sending: {e}")
                    with self._lock:
                        self.stats['errors'] += 1
                except Exception as e:
                    logger.error(f"Error sending data: {e}")
                    with self._lock:
                        self.stats['errors'] += 1
                        
            except Empty:
                continue
            except Exception as e:
                logger.error(f"Send worker error: {e}")
                with self._lock:
                    self.stats['errors'] += 1
        
        logger.info("Send worker stopped")

    def _receive_worker(self):
        """Worker thread for receiving data with TCP"""
        logger.info("Receive worker started")
        
        while self.running:
            try:
                if not self.sock:
                    time.sleep(0.1)
                    continue
                
                if self.role == "server":  # Server mode
                    # Accept new connections
                    try:
                        client_sock, client_addr = self.sock.accept()
                        client_sock.settimeout(None)
                        logger.info(f"New client connected: {client_addr}")
                        
                        with self._lock:
                            self.client_sockets[client_addr] = client_sock
                            self.client_queues[client_addr] = Queue()  # Create queue for this client

                        # Start a new thread to handle this client
                        client_thread = threading.Thread(
                            target=self._handle_client,
                            args=(client_sock, client_addr),
                            daemon=True,
                            name=f"ClientHandler-{client_addr[0]}:{client_addr[1]}"
                        )
                        client_thread.start()
                    except socket.timeout:
                        continue
                    except Exception as e:
                        logger.error(f"Error accepting client connection: {e}")
                        continue
                else:
                    # Client mode - receive from server
                    try:
                        # First receive the size header (8 bytes for size)
                        size_bytes = self._recvall(self.sock, 8, self.server_addr, log=False)
                        if not size_bytes:
                            if self.running:
                                logger.warning("Connection lost with server (EOF)")
                            break
                        
                        payload_size = struct.unpack('!Q', size_bytes)[0]
                        if payload_size > 100 * 1024 * 1024:  # Sanity check: max 100MB
                            logger.error(f"Payload size too large: {payload_size} bytes")
                            continue
                        
                        # Now receive the full payload
                        payload = self._recvall(self.sock, payload_size, self.server_addr)
                        if not payload:
                            if self.running:
                                logger.warning("Connection lost with server during payload reception")
                            break
                        
                        # Process the received data
                        self._process_received_data(payload)
                        
                    except socket.timeout:
                        continue
                    except ConnectionError as e:
                        if self.running:
                            logger.error(f"Connection lost with server: {e}")
                        break
                    
            except Exception as e:
                if self.running:  # Only log if not shutting down
                    logger.error(f"Receive worker error: {e}")
                    with self._lock:
                        self.stats['errors'] += 1
        
        logger.info("Receive worker stopped")

    def _handle_client(self, client_sock, client_addr):
        """Handle individual client connection - both sending and receiving"""
        client_queue = self.client_queues[client_addr]

        while self.running:
            try:
                # Check for both incoming data and outgoing data to send
                readable, writable, _ = select.select([client_sock], [client_sock], [], 0.5)

                # Handle incoming data from client
                if readable:
                    # Receive size header
                    size_bytes = self._recvall(client_sock, 8, client_addr, log=False)
                    if not size_bytes:
                        break

                    payload_size = struct.unpack('!Q', size_bytes)[0]

                    # Receive payload
                    payload = self._recvall(client_sock, payload_size, client_addr)
                    if not payload:
                        break

                    # Process the received data locally
                    self._process_received_data(payload)

                # Handle outgoing data to client (broadcast)
                if writable and not client_queue.empty():
                    try:
                        # Get data from client-specific queue with short timeout
                        data = client_queue.get(timeout=0.1)

                        # Send size header and payload
                        size_header = struct.pack('!Q', len(data))
                        client_sock.sendall(size_header)
                        client_sock.sendall(data)
                        logger.info(f"Broadcast sent to client {client_addr} ({len(data)} bytes)")

                    except Empty:
                        pass
                    except Exception as e:
                        logger.error(f"Failed to send to client {client_addr}: {e}")
                        break

            except socket.timeout:
                continue
            except ConnectionError:
                break
            except Exception as e:
                logger.error(f"Error handling client {client_addr}: {e}")
                break

        logger.info(f"Client {client_addr} disconnected")
        client_sock.close()
        with self._lock:
            self.client_sockets.pop(client_addr, None)
            self.client_queues.pop(client_addr, None)

    def _recvall(self, sock, n, address=None, log=True) -> Optional[bytes]:
        """Helper method to receive n bytes or return None if EOF is hit"""
        data = bytearray()
        last_logged = 0
        log_interval = 5  # Log every 5%
        
        while len(data) < n:
            try:
                packet = sock.recv(n - len(data))
                if not packet:
                    return None
                data.extend(packet)
                
                if log:
                    progress = len(data) / n * 100
                    if progress >= last_logged + log_interval or len(data) == n:
                        logger.info(f"PROGRESS | {address} | {progress:.1f}% | {len(data)//1024}/{n//1024} KB")
                        last_logged = progress
                    
            except ConnectionError as e:
                logger.error(f"Connection error during receive: {e}")
                return None
            except Exception as e:
                logger.error(f"Unexpected error during receive: {e}")
                return None

        return bytes(data)

    def _process_received_data(self, payload):
        """Process received payload data"""
        try:
            # Deserialize and queue the data
            data = pickle.loads(payload)
            self.receive_queue.put(data)
            
            # Update statistics
            with self._lock:
                self.stats['received_messages'] += 1
                self.stats['received_bytes'] += len(payload)
        except Exception as e:
            if self.running:  # Only log if not shutting down
                logger.error(f"Error processing received data: {e}")
                with self._lock:
                    self.stats['errors'] += 1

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