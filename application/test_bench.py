#!/usr/bin/env python3
# --------------------------------------------------------------------------------
# -- Test script for Federated Node
# -- Creates minimal setup for testing
# --------------------------------------------------------------------------------

import sys
from pathlib import Path

def create_test_environment():
    """Create minimal test environment for federated node."""
    
    # Create directories
    dirs = ["./images", "./config", "./checkpoint", "./temp"]
    for dir_path in dirs:
        Path(dir_path).mkdir(exist_ok=True)
        print(f"Created directory: {dir_path}")
    
    config_path = "./config/model.json"
    checkpoint_path = "./checkpoint/epoch_199.pkl"
    
    # Create some test images (if skimage is available)
    try:
        from skimage import data
        import numpy as np
        from PIL import Image
        
        # Save some test images
        test_images = {
            'chelsea.jpg': data.chelsea(),
            'astronaut.jpg': data.astronaut(),
            'coffee.jpg': data.coffee()
        }
        
        for name, img_array in test_images.items():
            img_path = Path("./images") / name
            if not img_path.exists():
                Image.fromarray(img_array).save(img_path)
                print(f"Created test image: {img_path}")
                
    except ImportError:
        print("Skimage not available - you'll need to add your own images to ./images/")
    
    print("\nTest environment created successfully!")
    print("You can now run the federated node with default settings:")
    print("python federated_node.py --role client")
    print("or")
    print("python federated_node.py --role server --dst-port 10000")

    return config_path, checkpoint_path


def run_test_client(config_path, checkpoint_path, src_ip, dst_ip, src_port=9999, dst_port=9999):
    """Run a test client node."""
    print("Starting test client node...")
    print(f"Source: {src_ip}:{src_port}")
    print(f"Destination: {dst_ip}:{dst_port}")
    
    # Import here to avoid circular imports
    from federate_node import FederatedNode, FederatedNodeConfig, NetworkConfig, ModelConfig, ImageProcessorConfig
    
    try:
        config = FederatedNodeConfig(
            role="client",
            image_folder = "./images",
            training_mode="manual",
            interactive_mode=True,
            network=NetworkConfig(
                src_ip=src_ip,
                dst_ip=dst_ip,
                src_port=src_port,
                dst_port=dst_port,
                server_ip='127.0.0.1',  # Use destination as server
                server_port=dst_port,
                role="client",
                sim_mode=False
            ),
            model=ModelConfig(
                config_path=config_path,
                checkpoint_path=checkpoint_path,
                device="cpu"
            ),
            image_processor=ImageProcessorConfig(
                image_folder="./images",
                target_size=(32, 32),
                channels=3
            )
        )
        
        with FederatedNode(config) as node:
            print("Test client started. Available commands:")
            print("  send_weight, send_image, show_received, clear_received, stats, help, exit")
            node.wait()
            
    except Exception as e:
        print(f"Error running test client: {e}")


def run_test_server(config_path, checkpoint_path):
    """Run a test server node."""
    print("Starting test server node...")
    
    from federate_node import FederatedNode, FederatedNodeConfig, NetworkConfig, ModelConfig, ImageProcessorConfig
    
    try:
        config = FederatedNodeConfig(
            role="server",
            image_folder = "./images",
            training_mode="manual",
            interactive_mode=True,
            network=NetworkConfig(
                # src_ip="10.0.1.2",
                # dst_ip="10.0.1.3",
                # src_port=9999,
                # dst_port=9999,
                # server_ip="10.0.1.2",
                src_ip="127.0.0.1",
                dst_ip="127.0.0.1",
                src_port=9999,
                dst_port=9998,
                server_ip ="127.0.0.1",            
                server_port=9999,
                role="server",
                sim_mode=False
            ),
            model=ModelConfig(
                config_path=config_path,
                checkpoint_path=checkpoint_path,
                device="cpu"
            ),
            image_processor=ImageProcessorConfig(
                image_folder="./images",
                target_size=(32, 32),
                channels=3
            )
        )
        
        with FederatedNode(config) as node:
            print("Test server started. Available commands:")
            print("  send_weight, send_image, show_received, clear_received, stats, help, exit")
            node.wait()
            
    except Exception as e:
        print(f"Error running test server: {e}")

def parse_address(addr_str: str) -> tuple:
    """Parse IP:port string into (ip, port) tuple."""
    if ':' in addr_str:
        ip, port = addr_str.split(':', 1)
        return ip, int(port) if port else 9999
    return addr_str, 9999

def main():
    """Main test script entry point."""
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python test_bench.py client <src_ip>:<src_port> <dst_ip>:<dst_port>")
        print("  Example: python test_bench.py client 192.168.1.2:9999 192.168.1.3:9999")
        print("  Note: Port is optional, defaults to 9999")
        print("  python test_bench.py server                    # Run test server")
        return
    
    role = sys.argv[1].lower()
    config_path, checkpoint_path = create_test_environment()

    if role == "client":
        if len(sys.argv) < 4:
            print("Error: client mode requires <src_ip>:<src_port> and <dst_ip>:<dst_port>")
            return
        src_ip, src_port = parse_address(sys.argv[2])
        dst_ip, dst_port = parse_address(sys.argv[3])
        
        # Update NetworkConfig in run_test_client with the parsed ports
        run_test_client(config_path, checkpoint_path, src_ip, dst_ip, src_port, dst_port)

    elif role == "server":
        run_test_server(config_path, checkpoint_path)

    else:
        print(f"Unknown command: {role}")
        print("Available commands: client, server")

if __name__ == "__main__":
    main()