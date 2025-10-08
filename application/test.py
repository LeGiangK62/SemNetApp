#!/usr/bin/env python3
# --------------------------------------------------------------------------------
# -- Test file for large data transfer strategies
# --------------------------------------------------------------------------------

import numpy as np
import os
import time
import socket
import sctp
import threading
import struct
from typing import List, Tuple
import queue

# Constants for different transfer methods
CHUNK_SIZE = {
    'UDP': 65507,  # Maximum UDP datagram size
    'SCTP': 1048576,  # 1MB chunks for SCTP
    'TCP': 524288,  # 512KB chunks for TCP
}

class TransferMethod:
    UDP = 'UDP'
    SCTP = 'SCTP'
    TCP = 'TCP'

def create_large_data(size_mb=17):
    """
    Create data of specified size in MB.
    
    Args:
        size_mb (int): Size in megabytes
    
    Returns:
        numpy.ndarray: Array of random data
    """
    # Calculate number of elements needed for specified MB
    # 1 MB = 1024 * 1024 bytes
    # Using float32 (4 bytes per element)
    bytes_per_element = 4  # float32
    num_elements = (size_mb * 1024 * 1024) // bytes_per_element
    
    print(f"Generating {size_mb}MB of data...")
    print(f"Number of elements: {num_elements:,}")
    
    # Create random data
    start_time = time.time()
    data = np.random.rand(num_elements).astype(np.float32)
    end_time = time.time()
    
    # Calculate actual size
    actual_size_mb = data.nbytes / (1024 * 1024)
    
    print(f"Generation completed in {end_time - start_time:.2f} seconds")
    print(f"Actual size: {actual_size_mb:.2f}MB")
    
    return data

def save_data(data, filename="large_data.npy"):
    """
    Save data to file.
    
    Args:
        data: Data to save
        filename (str): Output filename
    """
    print(f"\nSaving data to {filename}...")
    start_time = time.time()
    np.save(filename, data)
    end_time = time.time()
    
    # Get file size
    file_size_mb = os.path.getsize(filename) / (1024 * 1024)
    print(f"Data saved in {end_time - start_time:.2f} seconds")
    print(f"File size: {file_size_mb:.2f}MB")

def load_and_verify(filename="large_data.npy"):
    """
    Load and verify saved data.
    
    Args:
        filename (str): Input filename
    """
    print(f"\nLoading data from {filename}...")
    start_time = time.time()
    loaded_data = np.load(filename)
    end_time = time.time()
    
    print(f"Data loaded in {end_time - start_time:.2f} seconds")
    print(f"Loaded data shape: {loaded_data.shape}")
    print(f"Loaded data type: {loaded_data.dtype}")
    print(f"Memory size: {loaded_data.nbytes / (1024 * 1024):.2f}MB")
    
    return loaded_data

class DataTransferServer:
    def __init__(self, host='127.0.0.1', port=9999, method=TransferMethod.SCTP):
        self.host = host
        self.port = port
        self.method = method
        self.chunk_size = CHUNK_SIZE[method]
        self._stop_event = threading.Event()
        
    def start(self):
        if self.method == TransferMethod.SCTP:
            self._start_sctp_server()
        elif self.method == TransferMethod.TCP:
            self._start_tcp_server()
        else:
            self._start_udp_server()
            
    def _start_sctp_server(self):
        try:
            sock = sctp.sctpsocket_tcp(socket.AF_INET)
            sock.bind((self.host, self.port))
            sock.listen(1)
            
            print(f"SCTP Server listening on {self.host}:{self.port}")
            
            while not self._stop_event.is_set():
                conn, addr = sock.accept()
                print(f"Connection from {addr}")
                
                self._handle_sctp_connection(conn)
                
        except Exception as e:
            print(f"SCTP Server error: {e}")
        finally:
            sock.close()
            
    def _handle_sctp_connection(self, conn):
        try:
            # Receive data size first
            size_bytes = conn.recv(8)
            total_size = struct.unpack('!Q', size_bytes)[0]
            
            received_data = []
            received_size = 0
            
            while received_size < total_size:
                chunk = conn.recv(min(self.chunk_size, total_size - received_size))
                if not chunk:
                    break
                received_data.append(chunk)
                received_size += len(chunk)
                
                # Print progress
                progress = (received_size / total_size) * 100
                print(f"Received: {received_size}/{total_size} bytes ({progress:.1f}%)", end='\\r')
                
            print(f"\nReceived all data: {received_size} bytes")
            
            # Combine chunks and verify
            full_data = b''.join(received_data)
            # Here you would process the received data
            
        except Exception as e:
            print(f"Error handling SCTP connection: {e}")
        finally:
            conn.close()

class DataTransferClient:
    def __init__(self, host='127.0.0.1', port=9999, method=TransferMethod.SCTP):
        self.host = host
        self.port = port
        self.method = method
        self.chunk_size = CHUNK_SIZE[method]
        
    def send_data(self, data: np.ndarray):
        if self.method == TransferMethod.SCTP:
            self._send_sctp(data)
        elif self.method == TransferMethod.TCP:
            self._send_tcp(data)
        else:
            self._send_udp(data)
            
    def _send_sctp(self, data: np.ndarray):
        try:
            sock = sctp.sctpsocket_tcp(socket.AF_INET)
            sock.connect((self.host, self.port))
            
            # Convert numpy array to bytes
            data_bytes = data.tobytes()
            total_size = len(data_bytes)
            
            # Send total size first
            sock.send(struct.pack('!Q', total_size))
            
            # Send data in chunks
            sent_size = 0
            while sent_size < total_size:
                chunk = data_bytes[sent_size:sent_size + self.chunk_size]
                sock.send(chunk)
                sent_size += len(chunk)
                
                # Print progress
                progress = (sent_size / total_size) * 100
                print(f"Sent: {sent_size}/{total_size} bytes ({progress:.1f}%)", end='\\r')
                
            print(f"\nSent all data: {sent_size} bytes")
            
        except Exception as e:
            print(f"SCTP Client error: {e}")
        finally:
            sock.close()

def main():
    """Main function demonstrating different transfer methods."""
    # Parameters
    SIZE_MB = 17
    FILENAME = "large_data.npy"
    
    # Create test data
    data = create_large_data(SIZE_MB)
    
    # Example usage of SCTP transfer
    try:
        # Start server in a separate thread
        server = DataTransferServer(method=TransferMethod.SCTP)
        server_thread = threading.Thread(target=server.start)
        server_thread.daemon = True
        server_thread.start()
        
        # Give server time to start
        time.sleep(1)
        
        # Create client and send data
        client = DataTransferClient(method=TransferMethod.SCTP)
        client.send_data(data)
        
        # Let the transfer complete
        time.sleep(2)
        server._stop_event.set()
        
    except KeyboardInterrupt:
        print("\nTransfer interrupted by user")
    finally:
        if os.path.exists(FILENAME):
            os.remove(FILENAME)
            print(f"\nCleaned up {FILENAME}")

if __name__ == "__main__":
    main()