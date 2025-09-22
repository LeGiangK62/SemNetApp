
import sys
import os
# Add the parent directory (SemCom-Pytorch) to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import logging
from typing import Dict, Optional, Union
import torch
from torch import nn
import numpy as np
from models.swinjscc import SWINJSCC
from config import load_config
# from ..load_lib import *  # type: ignore

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

class ModelEntity:
    """Manages SWINJSCC weights for external system integration."""

    def __init__(
        self,   
        config_path: str,
        checkpoint_path: Optional[str] = None,
        device: str = "cpu"
    ):
        self.device = torch.device(device)
        self.state_dict: Dict[str, torch.Tensor] = {}

        # Load config and model
        self.args = load_config.set(config_path)
        logger.info(f"Loaded config: {config_path}")
        self.model = SWINJSCC(self.args, in_channel=3, class_num=10).to(self.device)
        logger.info(f"Initialized SWINJSCC on {self.device}")

        # Load checkpoint if provided
        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)

    def load_checkpoint(self, checkpoint_path: str):
        """Loads model checkpoint."""
        try:
            self.state_dict = torch.load(checkpoint_path, map_location=self.device)
            self.update_weights()
            logger.info(f"Loaded checkpoint: {checkpoint_path}")
        except FileNotFoundError as e:
            logger.error(f"Checkpoint not found: {checkpoint_path}")
            raise
        except Exception as e:
            logger.error(f"Checkpoint load failed: {e}")
            raise RuntimeError(f"Checkpoint load failed: {e}")

    def extract_weights(self, as_numpy: bool = True, split: bool = True) -> Dict[str, Union[Dict, torch.Tensor]]:
        """Extracts weights from state_dict."""
        if not self.state_dict:
            logger.error("Empty state_dict")
            raise RuntimeError("Empty state_dict")

        if not split:
            logger.debug("Extracted all weights")
            return {"all": self.state_dict}
        
        encoder = {k.replace("encoder.", ""): v.cpu().numpy() if as_numpy else v
                    for k, v in self.state_dict.items() if k.startswith("encoder.")}
        decoder = {k.replace("decoder.", ""): v.cpu().numpy() if as_numpy else v
                    for k, v in self.state_dict.items() if k.startswith("decoder.")}
        logger.debug(f"Extracted {len(encoder)} encoder, {len(decoder)} decoder weights")
        return {"encoder": encoder, "decoder": decoder}

    def de_extract_weights(self, weights_dict: Dict[str, Union[Dict, torch.Tensor]], as_numpy: bool = True, split: bool = True):
        """Loads weights into state_dict."""

        new_state: Dict[str, torch.Tensor] = {}
        if not split:
            if not (all_dict := weights_dict.get("all")):
                logger.error("Invalid weights_dict: missing 'all'")
                raise ValueError("Invalid weights_dict: missing 'all'")
            new_state = all_dict
            logger.debug("De-extracted all weights")
        else:
            for k, v in weights_dict.get("encoder", {}).items():
                new_state[f"encoder.{k}"] = torch.from_numpy(v) if as_numpy else v
            for k, v in weights_dict.get("decoder", {}).items():
                new_state[f"decoder.{k}"] = torch.from_numpy(v) if as_numpy else v
            
            logger.debug(f"De-extracted {len(weights_dict.get('encoder', {}))} encoder, "
                        f"{len(weights_dict.get('decoder', {}))} decoder weights")
        self.state_dict = new_state

    def update_weights(self):
        """Updates model with state_dict."""
        self.model.load_state_dict(self.state_dict, strict=False)
        logger.info("Updated model weights")

    def get_model(self) -> nn.Module:
        """Returns current model."""
        logger.debug("Returning model")
        return self.model
    
    def encoder(self, data: torch.Tensor, snr: int = 40) -> torch.Tensor:
        model = self.get_model()
        features, mask = model.encoder(data, snr, model.channel_number)
        return features*mask

    def decoder(self, data: torch.Tensor, snr: int = 40) -> torch.Tensor:
        return self.get_model().decoder(data, snr)

    def log_weights(self):
        """Logs layer counts."""
        weights = self.extract_weights(as_numpy=False, split=True)
        logger.info(f"Encoder layers: {len(weights['encoder'])}")
        logger.info(f"Decoder layers: {len(weights['decoder'])}")