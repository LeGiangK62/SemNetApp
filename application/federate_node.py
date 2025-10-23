# --------------------------------------------------------------------------------
# -- Copyright (c) 2025
# -- License : See license.txt for copying permission.
# -- --
# -- Project : Federated Learning with SwinJSCC over OAI Sidelink
# -- Purpose : Federated Node for coordinating training and inference
# -- Author  : hoanglh
# --------------------------------------------------------------------------------

import logging
import argparse
import threading
import time
import sys
import select
import pickle
import struct
from queue import Queue, Empty
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Optional, Dict, List, Any, Tuple
from pathlib import Path
import torch
import numpy as np

from network_driver import NetworkDriverEntity
from swinjscc_manager import ModelEntity
from image_processor import ImageProcessor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


class NodeRole(Enum):
    """Node roles in federated learning."""
    SERVER = "server"
    CLIENT = "client"


class TrainingMode(Enum):
    """Training modes for weight synchronization."""
    MANUAL = "manual"
    AUTO = "auto"


class NodeState(Enum):
    """Node operational states."""
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"

class DataType(IntEnum):
    """Data type identifiers for network communication."""
    WEIGHTS = 0
    IMAGE = 1

@dataclass
class NetworkConfig:
    """Network driver configuration."""
    interface: str = "tun0"
    src_ip: str = "127.0.0.1"
    src_port: int = 9999
    dst_ip: str = "127.0.0.1"
    dst_port: int = 9999
    server_ip: str = "10.0.1.1"
    server_port: int = 9999
    role: str = "client"
    sim_mode: bool = False


@dataclass
class ModelConfig:
    """Model entity configuration."""
    config_path: str
    checkpoint_path: str
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class ImageProcessorConfig:
    """Image processor configuration."""
    image_folder: str
    target_size: Tuple[int, int] = (32, 32)
    channels: int = 3
    random_select: bool = False
    recursive: bool = True


@dataclass
class FederatedNodeConfig:
    """Complete federated node configuration."""
    role: str
    training_mode: str = "manual"
    weight_send_interval: float = 5.0
    interactive_mode: bool = True
    image_folder: str = None
    snr: float = 10.0  # SNR in dB for image encoding
    network: NetworkConfig = field(default_factory=NetworkConfig)
    model: ModelConfig = None
    image_processor: ImageProcessorConfig = None

    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.role.lower() not in [r.value for r in NodeRole]:
            raise ValueError(f"Invalid role: {self.role}")
        if self.training_mode.lower() not in [m.value for m in TrainingMode]:
            raise ValueError(f"Invalid training mode: {self.training_mode}")
        if self.weight_send_interval <= 0:
            raise ValueError("Weight send interval must be positive")


class FederatedNodeException(Exception):
    """Base exception for federated node operations."""
    pass


class FederatedNode:
    """
    Federated learning node coordinating model training and image processing.
    
    This class manages the coordination between network communication, model updates,
    and image processing in a federated learning environment over OAI sidelink.
    
    Features:
    - Server/client roles with different responsibilities
    - Manual and automatic weight synchronization modes
    - Image encoding/decoding with SwinJSCC
    - Thread-safe operations with graceful shutdown
    - Interactive command interface
    - Integrated professional image processing with caching
    """

    # Class constants
    RECEIVE_TIMEOUT = 60.0
    THREAD_JOIN_TIMEOUT = 2.0
    WATCH_DRIVER_INTERVAL = 0.2
    DEFAULT_PORT = 9999

    def __init__(self, config: FederatedNodeConfig):
        """
        Initialize federated node with configuration.

        Args:
            config: Complete node configuration

        Raises:
            FederatedNodeException: If initialization fails
        """
        self.config = config
        self.role = NodeRole(config.role.lower())
        self.training_mode = TrainingMode(config.training_mode.lower())
        self.state = NodeState.STOPPED

        # Auto-create received images directory
        self._received_images = []  # List to store all received images
        self._transferred_images = []  # List to store all transferred (sent) images

        # Clean start: delete and recreate received images directory
        self._received_images_dir = Path(config.image_folder) / "received_images"
        
        # Remove existing directory if it exists
        if self._received_images_dir.exists():
            import shutil
            shutil.rmtree(self._received_images_dir)
            logger.info(f"Removed existing directory: {self._received_images_dir}")
        
        # Create fresh directory
        self._received_images_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Created fresh directory: {self._received_images_dir}")

        self.dst_addr = self.config.network.dst_ip

        # Initialize components
        try:
            self._init_components()
        except Exception as e:
            raise FederatedNodeException(f"Failed to initialize components: {e}")

        self.receive_queue: Queue = Queue()

        # Threading
        self._stop_event = threading.Event()
        self._threads: Dict[str, threading.Thread] = {}
        self._lock = threading.Lock()

        # Statistics
        self._stats = {
            'weights_sent': 0,
            'weights_received': 0,
            'images_sent': 0,
            'images_received': 0
        }

        logger.info(f"Initialized {self.role.value} node in {self.training_mode.value} mode")

    def _init_components(self):
        """Initialize network driver, model, and image processor."""
        # Network driver
        self.driver = NetworkDriverEntity(
            src_addr=(self.config.network.src_ip, self.config.network.src_port),
            dst_addr=(self.config.network.dst_ip, self.config.network.dst_port),
            server_addr=(self.config.network.server_ip, self.config.network.server_port),
            role=self.config.network.role,
            sim_mode=self.config.network.sim_mode
        )

        # Model entity
        if not self.config.model:
            raise ValueError("Model configuration is required")
        self.model = ModelEntity(
            self.config.model.config_path,
            self.config.model.checkpoint_path,
            self.config.model.device
        )

        # Image processor with new professional implementation
        if not self.config.image_processor:
            raise ValueError("Image processor configuration is required")
        self.image_processor = ImageProcessor({
            'image_folder': self.config.image_processor.image_folder,
            'target_size': self.config.image_processor.target_size,
            'channels': self.config.image_processor.channels,
            'random_select': self.config.image_processor.random_select,
            'recursive': self.config.image_processor.recursive
        })

    @property
    def is_running(self) -> bool:
        """Check if node is running."""
        return self.state == NodeState.RUNNING

    @property
    def statistics(self) -> Dict[str, Any]:
        """Get node statistics including image processor stats."""
        with self._lock:
            node_stats = self._stats.copy()
        
        # Add image processor statistics
        img_stats = self.image_processor.statistics
        return {**node_stats, 'image_processor': img_stats}

    def send_weights(self) -> Tuple[bool, int]:
        """
        Send model weights to server (client) or broadcast to clients (server).

        Returns:
            Tuple[bool, int]: (success, number of bytes transferred)
        """
        try:
            weights = self.model.extract_weights(as_numpy=True, split=True)

            # Serialize the weights dictionary using pickle
            weights_bytes = pickle.dumps(weights)
            
            # Add data type header (1 byte for type + serialized data)
            data_with_header = bytes([DataType.WEIGHTS]) + weights_bytes
            
            if self.role == NodeRole.SERVER:
                # Broadcast to all clients
                original_dst = self.driver.dst_addr
                self.driver.dst_addr = 0xFFFF  # Broadcast address

                success = self.driver.send_data(data_with_header)
                
                self.driver.dst_addr = original_dst
                
                if success:
                    logger.info("Broadcast weights to all clients")
                    with self._lock:
                        self._stats['weights_sent'] += 1
                else:
                    logger.error("Failed to broadcast weights")
            else:
                # Send to server
                success = self.driver.send_data(data_with_header)

                if success:
                    logger.info("Sent weights to server")
                    with self._lock:
                        self._stats['weights_sent'] += 1
                else:
                    logger.error("Failed to send weights")

            byte_count = len(data_with_header) if success else 0
            
            logger.info(f"Sent {byte_count:.2f} bytes of weights")
            return success, byte_count
            
        except Exception as e:
            logger.error(f"Error sending weights: {e}")
            return False, 0

    def transfer_image(self, image_path: Optional[str] = None) -> Tuple[bool, int]:
        """
        Transfer compressed image using the professional image processor.

        Args:
            image_path: Path to image file, None for random selection

        Returns:
            Tuple[bool, int]: (success, number of bytes transferred)
        """
        try:
            # Load and preprocess image using new processor
            img = self.image_processor.load_image(image_path)
            img_tensor, img_resized = self.image_processor.preprocess_image(img, self.model.device)

            # Store the resized image for later display
            self._transferred_images.append(img_resized)

            # Encode image
            encoded_image = self.model.encoder(img_tensor, self.config.snr)

            # Get tensor info
            tensor_numpy = encoded_image.cpu().detach().numpy()
            tensor_shape = tensor_numpy.shape
            tensor_dtype = tensor_numpy.dtype

            # Create header with shape information
            # Format:
            #   data_type (1 byte) +
            #   dest_ip_len (1 byte) +
            #   dest_ip_str +
            #   num_dims (1 byte) +
            #   dimensions (4 bytes each) +
            #   dtype_len (1 byte) +
            #   dtype_str +
            #   data
            header = bytes([DataType.IMAGE])

            # Add destination IP
            dest_ip_bytes = self.dst_addr.encode('utf-8')
            header += bytes([len(dest_ip_bytes)])  # Length of IP string
            header += dest_ip_bytes  # IP address string

            header += bytes([len(tensor_shape)])  # Number of dimensions

            # Add each dimension (4 bytes each)
            for dim in tensor_shape:
                header += struct.pack('I', dim)

            # Add dtype info
            dtype_str = str(tensor_dtype)
            header += bytes([len(dtype_str)])  # Length of dtype string
            header += dtype_str.encode('utf-8')  # Dtype string

            # Add the actual data
            data_with_header = header + tensor_numpy.tobytes()

            # Send encoded image
            success = self.driver.send_data(data_with_header)
            if success:
                byte_count = len(data_with_header)
                logger.info(f"Transferred image: {image_path or 'random'}")
                with self._lock:
                    self._stats['images_sent'] += 1
            else:
                byte_count = 0
                logger.error("Failed to transfer image")


            logger.debug(f"Sent {byte_count:.2f} bytes of image")

            return success, byte_count

        except Exception as e:
            logger.error(f"Error transferring image: {e}")
            return False, 0

    def get_download_speed(self, timeout: float = 1.0) -> Tuple[float, float]:
        """
        Get data from receive queue.
        
        Args:
            timeout: Maximum time to wait for data
            
        Returns:
            Received data, rev_time or None if timeout
        """
        try:
            return self.receive_queue.get(timeout=timeout)
        except Empty:
            return 0.0, 0.0

    def _auto_weight_sender(self):
        """Thread worker for automatic weight sending."""
        logger.info(f"Auto weight sender started (interval: {self.config.weight_send_interval}s)")
        
        while not self._stop_event.wait(self.config.weight_send_interval):
            if not self.is_running:
                break
            self.send_weights()

        logger.info("Auto weight sender stopped")

    def _data_receiver(self):
        """Unified background thread for processing all incoming data."""
        logger.info("Data receiver started")
        
        while not self._stop_event.is_set():
            if not self.is_running:
                break
            
            try:
                start_time = time.time()

                # Receive data with header
                data_with_header = self.driver.receive_data(timeout=1.0)

                if data_with_header is not None and len(data_with_header) > 0:
                    # Extract data type from first byte
                    data_type = data_with_header[0]
                    actual_data = data_with_header[1:]  # Rest is actual data

                    receive_byte_count = len(actual_data)

                    if data_type == DataType.WEIGHTS:
                        self._process_received_weights(actual_data)
                    elif data_type == DataType.IMAGE:
                        # Read destination IP
                        dest_ip_len = actual_data[0]
                        dest_ip = actual_data[1:1+dest_ip_len].decode('utf-8')

                        # Check if this image is for us
                        if dest_ip == self.driver.src_addr[0] or self.role == NodeRole.CLIENT:
                            # Process the image (for intended recipient or all clients)
                            self._process_received_image(actual_data[1 + dest_ip_len:])
                        elif self.role == NodeRole.SERVER:
                            # Server: Forward to the specific destination client
                            logger.info(f"Forwarding image to {dest_ip}")
                            self.driver.send_data(data_with_header, dest_ip=dest_ip)
                    else:
                        logger.warning(f"Unknown data type received: {data_type}")
                    
                    rev_time = time.time() - start_time
                    self.receive_queue.put((receive_byte_count, rev_time))
                    
            except Exception as e:
                logger.error(f"Error in data receiver: {e}")

        logger.info("Data receiver stopped")

    def _process_received_weights(self, weights_data: bytes):
        """
        Process received weights data.
        For server: Accumulate weights from clients and average when timeout or threshold reached.
        For client: Simply update local weights with received global weights.
        Handles encoder and decoder weights separately.
        """
        try:
            weights = pickle.loads(weights_data)
            
            if self.role == NodeRole.SERVER:
                # Initialize accumulated weights if not exists
                if not hasattr(self, '_accumulated_weights'):
                    self._accumulated_weights = {'encoder': [], 'decoder': []}
                    self._min_clients = 2  # Minimum number of clients required for averaging
                
                # Split encoder and decoder weights
                encoder_weights = weights['encoder']
                decoder_weights = weights['decoder']
                
                # Accumulate received weights separately
                self._accumulated_weights['encoder'].append(encoder_weights)
                self._accumulated_weights['decoder'].append(decoder_weights)
                
                # Check if we should perform averaging and broadcasting
                should_average = False
                
                # Check if we have enough clients
                if len(self._accumulated_weights['encoder']) >= self._min_clients:
                    logger.info(f"Received weights from {len(self._accumulated_weights['encoder'])} clients")
                    should_average = True
                
                if should_average:
                    # Average the accumulated weights for encoder and decoder separately
                    avg_weights = {'encoder': {}, 'decoder': {}}
                    
                    # Process encoder weights
                    for key in self._accumulated_weights['encoder'][0].keys():
                        # Stack weights from all clients for this layer
                        stacked = np.stack([w[key] for w in self._accumulated_weights['encoder']], axis=0)
                        # Compute mean across clients
                        avg_weights['encoder'][key] = np.mean(stacked, axis=0)
                    
                    # Process decoder weights
                    for key in self._accumulated_weights['decoder'][0].keys():
                        # Stack weights from all clients for this layer
                        stacked = np.stack([w[key] for w in self._accumulated_weights['decoder']], axis=0)
                        # Compute mean across clients
                        avg_weights['decoder'][key] = np.mean(stacked, axis=0)
                    
                    # Update server's model with averaged weights
                    self.model.state_dict = self.model.de_extract_weights(weights, as_numpy=True, split=True)
                    self.model.update_weights()
                    
                    # Broadcast the averaged weights to all clients
                    self.send_weights()
                    
                    # Reset accumulation
                    self._accumulated_weights = {'encoder': [], 'decoder': []}
                    
                    logger.info(f"Averaged and broadcast weights from {len(self._accumulated_weights['encoder'])} clients")
            else:
                # Client simply updates its weights with received global weights
                # Note: weights are already split into encoder/decoder parts
                self.model.de_extract_weights(weights, as_numpy=True, split=True)
                self.model.update_weights()
                logger.info("Updated local weights with global weights from server")
            
            with self._lock:
                self._stats['weights_received'] += 1
            
        except Exception as e:
            logger.error(f"Error processing weights: {e}")
            logger.debug(f"Weights structure: {type(weights)}")
            if isinstance(weights, dict):
                logger.debug(f"Keys in weights: {weights.keys()}")

    def _process_received_image(self, image_data: bytes):
        """Process received image data with shape reconstruction."""
        try:
            offset = 0
            
            # Read number of dimensions
            num_dims = image_data[offset]
            offset += 1
            
            # Read tensor shape
            tensor_shape = []
            for _ in range(num_dims):
                dim = struct.unpack('I', image_data[offset:offset+4])[0]
                tensor_shape.append(dim)
                offset += 4
            
            # Read dtype info
            dtype_len = image_data[offset]
            offset += 1
            dtype_str = image_data[offset:offset+dtype_len].decode('utf-8')
            offset += dtype_len
            
            # Get the actual tensor data
            tensor_data = image_data[offset:]
            
            # Reconstruct tensor
            image_array = np.frombuffer(tensor_data, dtype=dtype_str)
            
            # Make array writable to fix the PyTorch warning
            image_array = image_array.copy()
            
            # Reshape to original tensor shape
            encoded_image = torch.from_numpy(image_array.reshape(tensor_shape))
            
            logger.info(f"Reconstructed tensor shape: {tensor_shape}, dtype: {dtype_str}")
            
            # Decode image
            img_tensor = self.model.decoder(encoded_image)
            img = self.image_processor.postprocess_image(img_tensor)
            
            # Store and save
            self._received_images.append(img)
            
            # Auto-save
            self._received_images_dir.mkdir(parents=True, exist_ok=True)
            timestamp = int(time.time())
            save_path = self._received_images_dir / f"image_{timestamp}.jpg"
            
            if self.image_processor.save_image(img, save_path):
                logger.info(f"Auto-saved received image: {save_path.name} | Shape: {img.shape}")
            
            with self._lock:
                self._stats['images_received'] += 1
                
        except Exception as e:
            logger.error(f"Error processing image: {e}")
            logger.debug(f"Image data length: {len(image_data)}, first 20 bytes: {image_data[:20]}")

    def _command_processor(self):
        """Thread worker for processing interactive commands."""
        logger.info("Interactive mode started")
        logger.info("Commands: " \
            "send_weight, send_image, show_received, clear_received, stats, help, exit")
        
        commands = {
            'send_weight': self._cmd_send_weight,
            'send_image': self._cmd_send_image,
            'show_received': self._cmd_show_received,  # Display all received images
            'show_transferred': self._cmd_show_transferred,  # Display all transferred images
            'show_both': self._cmd_show_both,  # Display both transferred and received images
            'clear_received': self._cmd_clear_received,  # Clear from memory
            'calculate_image': self._cmd_error_check,
            'stats': self._cmd_stats,
            'help': self._cmd_help,
            'exit': self._cmd_exit
        }

        while not self._stop_event.is_set():
            try:
                ready, _, _ = select.select([sys.stdin], [], [], 0.5)
                if ready and not self._stop_event.is_set():
                    cmd = sys.stdin.readline().strip().lower()
                    if cmd in commands:
                        commands[cmd]()
                    elif cmd:
                        logger.info(f"Unknown command: {cmd}. Type 'help' for available commands.")
                        
            except Exception as e:
                logger.error(f"Command processor error: {e}")

        logger.info("Interactive mode stopped")

    def _cmd_send_weight(self):
        """Command: Send weights."""
        if self.training_mode == TrainingMode.AUTO:
            logger.info("Cannot send weights manually in auto mode")
        else:
            self.send_weights()

    def _cmd_send_image(self):
        """Command: Send image."""
        self.transfer_image()

    def _cmd_error_check(self) -> Dict[str, float]:
        """Command: Calculate MSE, PSNR, SSIM, Hist.Corr, Edge.Sim 
        between transferred and received images."""
        results = self.image_processor.compare_image_lists(
            self._transferred_images,
            self._received_images
        )

        return results
        

    def _cmd_show_received(self):
        """Command: Display all received images."""
        if not self._received_images:
            logger.info("No images received yet")
            return

        logger.info(f"Displaying {len(self._received_images)} received images:")

        # Show info for each image
        for i, img in enumerate(self._received_images, 1):
            logger.info(f"  Image {i}: shape {img.shape}")

        # Display all images using image processor
        try:
            titles = [f"Received #{i}" for i in range(1, len(self._received_images) + 1)]

            # Use the professional image processor display method
            self.image_processor.display_images(
                self._received_images,
                titles=titles,
                figsize=(15, 10),  # Larger figure for multiple images
                image_type="received"
            )

        except Exception as e:
            logger.error(f"Error displaying images: {e}")
            logger.info("Images are saved in ./received_images/ folder")

    def _cmd_show_transferred(self):
        """Command: Display all transferred (sent) images."""
        if not self._transferred_images:
            logger.info("No images transferred yet")
            return

        logger.info(f"Displaying {len(self._transferred_images)} transferred images:")

        # Show info for each image
        for i, img in enumerate(self._transferred_images, 1):
            logger.info(f"  Image {i}: shape {img.shape}")

        # Display all images using image processor
        try:
            titles = [f"Transferred #{i}" for i in range(1, len(self._transferred_images) + 1)]

            # Use the professional image processor display method
            self.image_processor.display_images(
                self._transferred_images,
                titles=titles,
                figsize=(15, 10),  # Larger figure for multiple images
                image_type="transferred"
            )

        except Exception as e:
            logger.error(f"Error displaying images: {e}")

    def _cmd_show_both(self):
        """Command: Display both transferred and received images in separate figures."""
        if not self._transferred_images and not self._received_images:
            logger.info("No images to display (neither transferred nor received)")
            return

        logger.info("=== Displaying Transferred and Received Images ===")

        # Call existing methods to display images
        logger.info("\n[Figure 1: Transferred Images]")
        self._cmd_show_transferred()

        logger.info("\n[Figure 2: Received Images]")
        self._cmd_show_received()

    def _cmd_clear_received(self):
        """Command: Clear received images from memory."""
        count = len(self._received_images)
        self._received_images.clear()
        logger.info(f"Cleared {count} received images from memory")
        logger.info("Note: Saved files in ./received_images/ are not deleted")

    def _cmd_stats(self):
        """Command: Show statistics."""
        stats = self.statistics
        logger.info("=== Node Statistics ===")
        for key, value in stats.items():
            if isinstance(value, dict):
                logger.info(f"{key.replace('_', ' ').title()}:")
                for subkey, subvalue in value.items():
                    logger.info(f"  {subkey}: {subvalue}")
            else:
                logger.info(f"{key.replace('_', ' ').title()}: {value}")

    def _cmd_help(self):
        """Command: Show help."""
        help_text = """
Available commands:
  send_weight       - Send/broadcast model weights
  send_image        - Send compressed image
  show_received     - Display all received images
  show_transferred  - Display all transferred (sent) images
  show_both         - Display both transferred and received images in separate figures
  clear_received    - Clear received images from memory
  calculate_image   - Calculate MSE, PSNR, and SSIM metrics
  stats             - Show node and image processor statistics
  help              - Show this help message
  exit              - Stop the node
        """
        logger.info(help_text.strip())

    def _cmd_exit(self):
        """Command: Exit node."""
        logger.info("Exit command received")
        self._stop_event.set()  # Signal shutdown

    def start(self) -> bool:
        """Start the federated node."""
        if self.is_running:
            logger.warning("Node already running")
            return True

        logger.info("Starting federated node...")
        self.state = NodeState.STARTING

        try:
            # Start network driver
            if not self.driver.start():
                raise FederatedNodeException("Failed to start network driver")
            
            # Clear stop event
            self._stop_event.clear()
            self.state = NodeState.RUNNING
            
            # Start worker threads
            if self.training_mode == TrainingMode.AUTO:
                self._threads['weight_sender'] = threading.Thread(
                    target=self._auto_weight_sender,
                    name="AutoWeightSender",
                    daemon=True
                )
                
            self._threads['data_receiver'] = threading.Thread(
                target=self._data_receiver,
                name="DataReceiver",
                daemon=True
            )
            
            if self.config.interactive_mode:
                self._threads['command_processor'] = threading.Thread(
                    target=self._command_processor,
                    name="CommandProcessor",
                    daemon=True
                )

            # Start all threads
            for thread in self._threads.values():
                thread.start()

            logger.info(f"Federated node started with {len(self._threads)} worker threads")
            return True
            
        except Exception as e:
            logger.error(f"Failed to start node: {e}")
            self.state = NodeState.STOPPED
            return False

    def stop(self, timeout: float = None) -> bool:
        """Stop the federated node gracefully."""
        # Prevent duplicate stops
        if self.state in [NodeState.STOPPED, NodeState.STOPPING]:
            return True
    
        timeout = timeout or self.THREAD_JOIN_TIMEOUT
        logger.info("Stopping federated node...")
        self.state = NodeState.STOPPING

        # Signal all threads to stop
        self._stop_event.set()

        # Wait for threads to finish
        for name, thread in self._threads.items():
            if thread.is_alive():
                logger.debug(f"Waiting for thread {name} to stop...")
                thread.join(timeout=timeout)
                if thread.is_alive():
                    logger.warning(f"Thread {name} did not stop gracefully")

        # Stop network driver
        self.driver.stop()

        # Clear threads
        self._threads.clear()

        # Show final statistics
        stats = self.statistics
        logger.info("========= Final Statistics =========")
        for key, value in stats.items():
            if isinstance(value, dict):
                logger.info(f"{key.replace('_', ' ').title()}:")
                for subkey, subvalue in value.items():
                    logger.info(f"  {subkey}: {subvalue}")
            else:
                logger.info(f"{key.replace('_', ' ').title()}: {value}")
        
        logger.info("====================================")

        self.state = NodeState.STOPPED
        logger.info("Federated node stopped")
        return True

    def wait(self):
        """Wait for the node to complete (blocking)."""
        try:
            while self.is_running and not self._stop_event.is_set():
                time.sleep(0.1)
            
            # Cleanup when exiting wait loop
            if self.state != NodeState.STOPPED:
                self.stop()
                
        except KeyboardInterrupt:
            logger.info("Interrupted by user")
            self.stop()

    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()


def create_config_from_args(args) -> FederatedNodeConfig:
    """Create configuration from command line arguments."""
    network_config = NetworkConfig(
        interface=args.interface,
        src_ip=args.src_ip,
        src_port=args.src_port,
        dst_ip=args.dst_ip,
        dst_port=args.dst_port,
        server_ip=args.server_ip,
        server_port=args.server_port,
        role=args.role,
        sim_mode=args.sim
    )
    
    model_config = ModelConfig(
        config_path=args.model_config,
        checkpoint_path=args.model_checkpoint,
        device=args.device
    )
    
    image_config = ImageProcessorConfig(
        image_folder=args.image_folder + "/send_images",
        target_size=tuple(args.image_size),
        channels=args.image_channels,
        random_select=not args.no_random,
        recursive=args.recursive
    )
    
    return FederatedNodeConfig(
        role=args.role,
        training_mode=args.training_mode,
        weight_send_interval=args.weight_interval,
        interactive_mode=not args.no_interactive,
        image_folder=args.image_folder,
        network=network_config,
        model=model_config,
        image_processor=image_config
    )

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Federated Learning Node with SwinJSCC over OAI Sidelink",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Node configuration
    parser.add_argument("--role", choices=["server", "client"], required=True,
                       help="Node role in federated learning")
    parser.add_argument("--training-mode", choices=["manual", "auto"], default="manual",
                       help="Weight synchronization mode")
    parser.add_argument("--weight-interval", type=float, default=5.0,
                       help="Weight send interval in auto mode (seconds)")
    parser.add_argument("--no-interactive", action="store_true",
                       help="Disable interactive command mode")
    
    # Network configuration
    parser.add_argument("--interface", default="tun0", help="Network interface")
    parser.add_argument("--src-ip", default="127.0.0.1", help="Source IP address")
    parser.add_argument("--dst-ip", default="127.0.0.1", help="Destination IP address")
    parser.add_argument("--src-port", type=int, default=9999, help="Source port")
    parser.add_argument("--dst-port", type=int, default=9999, help="Destination port")
    parser.add_argument("--sim", action="store_true", default=False, help="Simulation mode")
    
    # Model configuration
    parser.add_argument("--model-config", required=True, help="Path to model config file")
    parser.add_argument("--model-checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--device", default="auto", help="Device (cuda/cpu/auto)")
    
    # Image processor configuration
    parser.add_argument("--image-folder", required=True, help="Image folder path")
    parser.add_argument("--image-size", type=int, nargs=2, default=[32, 32], 
                       help="Target image size (height width)")
    parser.add_argument("--image-channels", type=int, choices=[1, 3], default=3,
                       help="Number of image channels")
    parser.add_argument("--no-random", action="store_true", help="Disable random image selection")
    parser.add_argument("--no-recursive", dest="recursive", action="store_false", default=True,
                       help="Disable recursive folder search")
    
    args = parser.parse_args()
    
    # Handle auto device selection
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    try:
        config = create_config_from_args(args)
        
        # Create and run node
        with FederatedNode(config) as node:
            logger.info("Node started. Press Ctrl+C to stop.")
            node.wait()
            
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
