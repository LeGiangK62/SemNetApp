# --------------------------------------------------------------------------------
# -- Copyright (c) 2025
# -- License : See license.txt for copying permission.
# -- --
# -- Project : Federated Learning with SwinJSCC over OAI Sidelink
# -- Purpose : Professional Image Processing for Federated Learning
# -- Author  : hoanglh
# --------------------------------------------------------------------------------

import logging
import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Dict, Union, Tuple, Any
from contextlib import contextmanager
import numpy as np
import torch
from skimage import data, io, transform
from skimage.color import rgb2gray, gray2rgb
from skimage.metrics import peak_signal_noise_ratio, structural_similarity, mean_squared_error
import matplotlib.pyplot as plt
import cv2
import torch.nn as nn

import torch.nn.functional as F
import piq

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)


@dataclass
class ImageProcessorConfig:
    """Configuration for ImageProcessor with optimal defaults."""
    image_folder: Optional[Union[str, Path]] = None
    target_size: Tuple[int, int] = (32, 32)
    channels: int = 3
    random_select: bool = True
    recursive: bool = True
    normalize_range: Tuple[float, float] = (0.0, 1.0)
    max_cache_size: int = 100
    valid_extensions: frozenset = field(
        default_factory=lambda: frozenset(['.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'])
    )

    def __post_init__(self):
        """Validate configuration."""
        if self.image_folder:
            self.image_folder = Path(self.image_folder)
        if self.target_size[0] <= 0 or self.target_size[1] <= 0:
            raise ValueError("Target size must be positive")
        if self.channels not in [1, 3]:
            raise ValueError("Channels must be 1 (grayscale) or 3 (RGB)")
        if self.normalize_range[0] >= self.normalize_range[1]:
            raise ValueError("Invalid normalization range")


@dataclass
class ImageComparisonResult:
    """Image comparison metrics with comprehensive quality assessment."""
    psnr: float
    ssim: float
    mse: float
    mae: float
    rmse: float
    histogram_correlation: Optional[float] = None
    edge_similarity: Optional[float] = None
    
    def to_dict(self) -> Dict[str, float]:
        """Convert to dictionary format."""
        return {k: v for k, v in self.__dict__.items() if v is not None}
    
    @property
    def quality_score(self) -> float:
        """Overall quality score [0-1]."""
        return (self.ssim + (1.0 - self.mae/255.0)) / 2.0
    
    @property
    def distortion_level(self) -> str:
        """Qualitative distortion assessment."""
        if self.psnr >= 40:
            return "Excellent"
        elif self.psnr >= 30:
            return "Good"
        elif self.psnr >= 20:
            return "Fair"
        return "Poor"
    
    def __str__(self) -> str:
        """String representation."""
        return (f"PSNR: {self.psnr:.2f} dB | SSIM: {self.ssim:.4f} | "
                f"Quality: {self.quality_score:.3f} ({self.distortion_level})")


class ImageProcessorError(Exception):
    """Base exception for image processor operations."""
    pass


class ImageProcessor:
    """
    Professional image processor for federated learning with SwinJSCC.
    
    Features:
    - High-performance caching (enabled by default)
    - Multiple image sources (files, folders, skimage datasets)
    - Comprehensive quality metrics (PSNR, SSIM, etc.)
    - Reference image comparison system
    - Optimized preprocessing/postprocessing pipeline
    """

    # Built-in skimage datasets
    SKIMAGE_SOURCES = {
        'astronaut': data.astronaut, 'camera': data.camera, 'cat': data.cat,
        'checkerboard': data.checkerboard, 'chelsea': data.chelsea, 'coffee': data.coffee,
        'coins': data.coins, 'horse': data.horse, 'hubble': data.hubble_deep_field,
        'moon': data.moon, 'page': data.page, 'rocket': data.rocket, 'text': data.text
    }

    def __init__(self, config: Union[ImageProcessorConfig, Dict] = None):
        """Initialize with configuration."""
        if isinstance(config, dict):
            config = ImageProcessorConfig(**config)
        elif config is None:
            config = ImageProcessorConfig()
        
        self.config = config
        self._image_cache: Dict[str, np.ndarray] = {}
        self._reference_images: Dict[str, np.ndarray] = {}
        self._available_images: Optional[List[Path]] = None
        self._stats = {
            'images_loaded': 0, 'cache_hits': 0, 'cache_misses': 0,
            'preprocessing_ops': 0, 'postprocessing_ops': 0, 'comparisons': 0
        }

        self.counter = 0  # Counter for image selection

        logger.info(f"ImageProcessor initialized: {self.config.target_size}, "
                   f"cache_size={self.config.max_cache_size}")

    @property
    def statistics(self) -> Dict[str, Any]:
        """Get processor statistics."""
        cache_ratio = (self._stats['cache_hits'] / 
                      max(1, self._stats['cache_hits'] + self._stats['cache_misses']))
        return {**self._stats, 'cache_hit_ratio': cache_ratio}

    def clear_cache(self):
        """Clear all cached data."""
        self._image_cache.clear()
        self._reference_images.clear()
        self._available_images = None
        logger.info("Cache cleared")

    def _scan_image_folder(self) -> List[Path]:
        """Scan folder for valid image files."""
        if not self.config.image_folder or not self.config.image_folder.exists():
            raise ImageProcessorError(f"Image folder not found: {self.config.image_folder}")

        pattern = "**/*" if self.config.recursive else "*"
        images = [p for p in self.config.image_folder.glob(pattern)
                 if p.is_file() and p.suffix.lower() in self.config.valid_extensions]

        if not images:
            raise ImageProcessorError(f"No valid images in {self.config.image_folder}")

        logger.info(f"Found {len(images)} images")
        return images

    def list_available_images(self, refresh: bool = False) -> List[Union[Path, str]]:
        """List all available images."""
        if self._available_images is None or refresh:
            if self.config.image_folder:
                self._available_images = self._scan_image_folder()
            else:
                self._available_images = list(self.SKIMAGE_SOURCES.keys())
        return self._available_images.copy()

    def _load_with_cache(self, key: str, loader_func) -> np.ndarray:
        """Load image with caching support."""
        if key in self._image_cache:
            self._stats['cache_hits'] += 1
            return self._image_cache[key].copy()

        img = loader_func()
        self._stats['cache_misses'] += 1

        # Cache management (FIFO eviction)
        if len(self._image_cache) >= self.config.max_cache_size:
            oldest_key = next(iter(self._image_cache))
            del self._image_cache[oldest_key]

        self._image_cache[key] = img.copy()
        return img

    def _validate_image(self, img: np.ndarray) -> np.ndarray:
        """Validate and convert image to required format."""
        if img.ndim < 2 or img.ndim > 3:
            raise ImageProcessorError(f"Invalid image dimensions: {img.ndim}")

        # Handle different formats
        if img.ndim == 2:  # Grayscale
            img = gray2rgb(img) if self.config.channels == 3 else img[..., np.newaxis]
        elif img.shape[-1] == 4:  # RGBA
            img = img[..., :3]
        elif img.shape[-1] == 3 and self.config.channels == 1:  # RGB to grayscale
            img = rgb2gray(img)[..., np.newaxis]

        # Ensure correct channels
        if img.shape[-1] != self.config.channels:
            raise ImageProcessorError(
                f"Channel mismatch: expected {self.config.channels}, got {img.shape[-1]}")

        # Convert to uint8
        if img.dtype != np.uint8:
            img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)

        return img

    def load_image(self, image_source: Optional[Union[str, Path]] = None) -> np.ndarray:
        """Load image from source with automatic caching."""
        try:
            if image_source:
                # Try file path first
                image_path = Path(image_source)
                if image_path.exists():
                    img = self._load_with_cache(str(image_path), lambda: io.imread(image_path))
                # Try skimage source
                elif str(image_source) in self.SKIMAGE_SOURCES:
                    img = self._load_with_cache(str(image_source), 
                                              lambda: self.SKIMAGE_SOURCES[str(image_source)]())
                else:
                    raise ImageProcessorError(f"Image source not found: {image_source}")
            else:
                # Random selection
                available = self.list_available_images()
                if not available:
                    raise ImageProcessorError("No images available")
                
                self.counter += 1
                if self.counter >= len(available):
                    self.counter = 0

                selected = np.random.choice(available) if self.config.random_select else available[self.counter]
                
                if isinstance(selected, Path):
                    img = self._load_with_cache(str(selected), lambda: io.imread(selected))
                else:
                    img = self._load_with_cache(selected, lambda: self.SKIMAGE_SOURCES[selected]())

            img = self._validate_image(img)
            self._stats['images_loaded'] += 1
            return img

        except Exception as e:
            raise ImageProcessorError(f"Failed to load image: {e}")

    def preprocess_image(self, img: np.ndarray, device: str = "cpu") -> Tuple[torch.Tensor, np.ndarray]:
        """Convert image to model input tensor."""
        try:
            # Resize with optimal settings
            img_resized = transform.resize(img, self.config.target_size, 
                                         anti_aliasing=True, preserve_range=False)
            img_resized = (img_resized * 255).astype(np.uint8)

            # Convert to tensor
            tensor = torch.from_numpy(img_resized).float()
            
            # Rearrange: (H,W,C) -> (1,C,H,W)
            if tensor.ndim == 3:
                tensor = tensor.permute(2, 0, 1).unsqueeze(0)
            else:
                tensor = tensor.unsqueeze(0).unsqueeze(0)
            
            # Normalize
            min_val, max_val = self.config.normalize_range
            tensor = tensor / 255.0 * (max_val - min_val) + min_val
            
            self._stats['preprocessing_ops'] += 1
            return tensor.to(device), img_resized

        except Exception as e:
            raise ImageProcessorError(f"Preprocessing failed: {e}")

    def postprocess_image(self, tensor: torch.Tensor) -> np.ndarray:
        """Convert tensor back to displayable image."""
        try:
            tensor = tensor.cpu().detach()
            
            # Remove batch dimension and rearrange
            if tensor.ndim == 4:
                tensor = tensor.squeeze(0)
            
            if tensor.shape[0] in [1, 3]:  # Channel first
                img = tensor.permute(1, 2, 0).numpy()
            else:
                img = tensor.numpy()
            
            # Denormalize
            min_val, max_val = self.config.normalize_range
            img = (img - min_val) / (max_val - min_val) * 255.0
            img = np.clip(img, 0, 255).astype(np.uint8)
            
            # Handle grayscale
            if img.shape[-1] == 1:
                img = img.squeeze(-1)
            
            self._stats['postprocessing_ops'] += 1
            return img

        except Exception as e:
            raise ImageProcessorError(f"Postprocessing failed: {e}")

    def save_image(self, img: np.ndarray, save_path: Union[str, Path]) -> bool:
        """Save image to file."""
        try:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            io.imsave(str(save_path), img)
            logger.info(f"Saved: {save_path}")
            return True
        except Exception as e:
            logger.error(f"Save failed: {e}")
            return False

    # Reference Image Management
    def set_reference_image(self, name: str, image: Union[np.ndarray, str, Path]):
        """Set reference image for comparisons."""
        try:
            if isinstance(image, (str, Path)):
                ref_img = self.load_image(image)
            else:
                ref_img = self._validate_image(image.copy())
            
            self._reference_images[name] = ref_img
            logger.info(f"Reference '{name}' set: {ref_img.shape}")
        except Exception as e:
            raise ImageProcessorError(f"Failed to set reference '{name}': {e}")

    def get_reference_image(self, name: str) -> Optional[np.ndarray]:
        """Get reference image by name."""
        return self._reference_images.get(name)

    def list_reference_images(self) -> List[str]:
        """List reference image names."""
        return list(self._reference_images.keys())

    # Image Comparison Methods
    def _prepare_for_comparison(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare images for comparison."""
        if img1.ndim != img2.ndim:
            raise ImageProcessorError(f"Dimension mismatch: {img1.ndim} vs {img2.ndim}")
        
        # Resize if needed
        if img1.shape[:2] != img2.shape[:2]:
            img1 = transform.resize(img1, img2.shape[:2], 
                                  anti_aliasing=True, preserve_range=True).astype(img2.dtype)
        
        # Handle channel differences
        if img1.ndim == 3 and img1.shape[2] != img2.shape[2]:
            if img1.shape[2] == 3 and img2.shape[2] == 1:
                img1 = rgb2gray(img1)[..., np.newaxis]
            elif img1.shape[2] == 1 and img2.shape[2] == 3:
                img2 = rgb2gray(img2)[..., np.newaxis]
        
        return img1.astype(np.float64), img2.astype(np.float64)

    def _calculate_advanced_metrics(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[float, float]:
        """Calculate histogram correlation and edge similarity."""
        try:
            # Histogram correlation
            if img1.ndim == 3:
                hist_corrs = []
                for i in range(img1.shape[2]):
                    h1 = np.histogram(img1[..., i], bins=256, range=(0, 256))[0]
                    h2 = np.histogram(img2[..., i], bins=256, range=(0, 256))[0]
                    corr = np.corrcoef(h1, h2)[0, 1]
                    if not np.isnan(corr):
                        hist_corrs.append(corr)
                hist_corr = np.mean(hist_corrs) if hist_corrs else 0.0
            else:
                h1 = np.histogram(img1, bins=256, range=(0, 256))[0]
                h2 = np.histogram(img2, bins=256, range=(0, 256))[0]
                hist_corr = np.corrcoef(h1, h2)[0, 1]
                hist_corr = hist_corr if not np.isnan(hist_corr) else 0.0

            # Edge similarity
            gray1 = cv2.cvtColor(img1.astype(np.uint8), cv2.COLOR_RGB2GRAY) if img1.ndim == 3 else img1.squeeze()
            gray2 = cv2.cvtColor(img2.astype(np.uint8), cv2.COLOR_RGB2GRAY) if img2.ndim == 3 else img2.squeeze()
            
            edges1 = cv2.Sobel(gray1, cv2.CV_64F, 1, 1, ksize=3)
            edges2 = cv2.Sobel(gray2, cv2.CV_64F, 1, 1, ksize=3)
            
            # Normalize
            if np.max(np.abs(edges1)) > 0:
                edges1 /= np.max(np.abs(edges1))
            if np.max(np.abs(edges2)) > 0:
                edges2 /= np.max(np.abs(edges2))
            
            edge_sim = np.corrcoef(edges1.flatten(), edges2.flatten())[0, 1]
            edge_sim = edge_sim if not np.isnan(edge_sim) else 0.0

            return hist_corr, edge_sim
        except Exception:
            return 0.0, 0.0
    
    def get_psnr(image, gt, max_val=255, mse=None):
        if mse is None:
            mse = F.mse_loss(image, gt)
        mse = torch.tensor(mse) if not isinstance(mse, torch.Tensor) else mse

        psnr = 10 * torch.log10(max_val**2 / mse)
        return psnr, mse

    def compute_ssim(gt, recon):
        # Normalize [0,1]
        gt = gt.float()
        recon = recon.float()
        gt = torch.clamp((gt - gt.min()) / (gt.max() - gt.min() + 1e-8), 0, 1)
        recon = torch.clamp((recon - recon.min()) / (recon.max() - recon.min() + 1e-8), 0, 1)

        if gt.ndim == 4:  # Batch figures
            N = gt.shape[0]
            ssim_vals = torch.zeros(N)
            for i in range(N):
                recon_img = recon[i].unsqueeze(0)  # [1, C, H, W]
                gt_img = gt[i].unsqueeze(0)
                ssim_vals[i] = piq.ssim(gt_img, recon_img, data_range=1.0)
            mean_ssim = torch.mean(ssim_vals)
            print(f"Average SSIM = {mean_ssim.item():.4f}")
            return mean_ssim.item()
        else:  # a figure
            if gt.ndim == 3:
                gt = gt.unsqueeze(0)
                recon = recon.unsqueeze(0)
            ssim_val = piq.ssim(gt, recon, data_range=1.0)
            print(f"SSIM = {ssim_val.item():.4f}")
            return ssim_val.item()
    def image_normalization(norm_type):
        def _inner(tensor: torch.Tensor):
            if norm_type == 'normalization':
                return tensor / 255.0
            elif norm_type == 'denormalization':
                return tensor * 255.0
            else:
                raise Exception('Unknown type of normalization')
        return _inner

    def compare_images(self, img1: np.ndarray, img2: np.ndarray, 
                      include_advanced: bool = True) -> ImageComparisonResult:
        """Compare two images with comprehensive metrics."""
        try:

            img1_prep, img2_prep = self._prepare_for_comparison(img1, img2)
            
            # Basic metrics
            recon = self.image_normalization('denormalization')(img2_prep)
            gt = self.image_normalization('denormalization')(img1_prep)
            
            criterion = nn.MSELoss()
            
            loss = criterion(gt, recon) 

            psnr_val, mse_val = self.get_psnr(image=None, gt=None, mse=loss)
            
            # SSIM
            ssim_val = self.compute_ssim(gt=img1_prep, recon=img2_prep)
            
            # Advanced metrics
            hist_corr, edge_sim = None, None
            if include_advanced:
                hist_corr, edge_sim = self._calculate_advanced_metrics(img1_prep, img2_prep)
            
            result = ImageComparisonResult(
                psnr=psnr_val, ssim=ssim_val, mse=mse_val,
                histogram_correlation=hist_corr, edge_similarity=edge_sim
            )
            
            self._stats['comparisons'] += 1
            return result

        except Exception as e:
            raise ImageProcessorError(f"Comparison failed: {e}")

    def compare_with_reference(self, current_image: np.ndarray, 
                             reference_name: str) -> ImageComparisonResult:
        """Compare with stored reference image."""
        ref_image = self.get_reference_image(reference_name)
        if ref_image is None:
            raise ImageProcessorError(f"Reference '{reference_name}' not found")
        return self.compare_images(ref_image, current_image)

    # Visualization Methods
    @contextmanager
    def display_context(self, figsize: Tuple[int, int] = (12, 8)):
        """Context manager for matplotlib operations."""       
        plt.figure(figsize=figsize)
        try:
            yield plt
        finally:
            plt.tight_layout()
            # Don't show - just prepare for saving

    def display_comparison(self, original: np.ndarray, compared: np.ndarray, 
                         results: ImageComparisonResult, title: str = "Image Comparison",
                         figsize: Tuple[int, int] = (15, 5), 
                         save_path: Optional[Union[str, Path]] = None):
        """Display side-by-side comparison with metrics."""
        with self.display_context(figsize):
            # Create difference image
            try:
                orig_prep, comp_prep = self._prepare_for_comparison(original, compared)
                diff_img = np.abs(orig_prep - comp_prep)
                diff_img = (diff_img / diff_img.max() * 255).astype(np.uint8) if diff_img.max() > 0 else diff_img.astype(np.uint8)
            except Exception:
                diff_img = np.zeros_like(original, dtype=np.uint8)
            
            # Plot images
            for i, (img, title_text) in enumerate(zip(
                [original, compared, diff_img], ["Original", "Compared", "Difference"])):
                plt.subplot(1, 3, i + 1)
                plt.imshow(img, cmap='gray' if img.ndim == 2 else None)
                plt.title(title_text)
                plt.axis('off')
            
            # Add metrics
            metrics_text = f"PSNR: {results.psnr:.2f} dB\nSSIM: {results.ssim:.4f}\n"
            metrics_text += f"Quality: {results.quality_score:.3f}\nLevel: {results.distortion_level}"
            
            plt.figtext(0.02, 0.02, metrics_text, fontsize=10, 
                       bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))
            plt.suptitle(title, fontsize=14, fontweight='bold')
            
            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                logger.info(f"Saved comparison: {save_path}")

    def display_images(self, 
                    images: Union[np.ndarray, List[np.ndarray]], 
                    titles: Optional[List[str]] = None,
                    figsize: Tuple[int, int] = (12, 8),
                    save_path: Optional[Union[str, Path]] = None):
        """Display single or multiple images in a grid."""
        if isinstance(images, np.ndarray):
            images = [images]
        
        n_images = len(images)
        if titles is None:
            titles = [f"Image {i+1}" for i in range(n_images)]
        
        # Calculate grid
        cols = min(4, int(np.ceil(np.sqrt(n_images))))
        rows = (n_images + cols - 1) // cols
        
        with self.display_context(figsize):
            for i, (img, title) in enumerate(zip(images, titles)):
                plt.subplot(rows, cols, i + 1)
                plt.imshow(img, cmap='gray' if img.ndim == 2 else None)
                plt.title(title, fontsize=10)
                plt.axis('off')
            
            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                logger.info(f"Saved: {save_path}")

        plt.show()  # Explicitly show the plot
        logger.info(f"Displayed {n_images} images")

    def process_and_display(self, image_source: Optional[Union[str, Path]] = None,
                           device: str = "cpu", save_path: Optional[Union[str, Path]] = None
                           ) -> Tuple[np.ndarray, torch.Tensor, np.ndarray]:
        """Complete processing pipeline with visualization."""
        original = self.load_image(image_source)
        tensor, _ = self.preprocess_image(original, device)
        reconstructed = self.postprocess_image(tensor)
        
        comparison = self.compare_images(original, reconstructed)
        self.display_comparison(original, reconstructed, comparison, 
                              "Original vs Reconstructed", save_path=save_path)
        
        return original, tensor, reconstructed

    def process_and_compare(self, image_source: Optional[Union[str, Path]] = None,
                          reference_name: Optional[str] = None, device: str = "cpu",
                          save_comparison: Optional[Union[str, Path]] = None
                          ) -> Tuple[np.ndarray, torch.Tensor, np.ndarray, ImageComparisonResult]:
        """Complete processing with reference comparison."""
        original, tensor, reconstructed = self.process_and_display(
            image_source, device, save_path=None)
        
        if reference_name:
            comparison = self.compare_with_reference(reconstructed, reference_name)
            ref_image = self.get_reference_image(reference_name)
            self.display_comparison(ref_image, reconstructed, comparison,
                                  f"Reference '{reference_name}' vs Reconstructed",
                                  save_path=save_comparison)
        else:
            comparison = self.compare_images(original, reconstructed)
            self.display_comparison(original, reconstructed, comparison,
                                  "Original vs Reconstructed", save_path=save_comparison)
        
        return original, tensor, reconstructed, comparison

    def get_info(self) -> Dict[str, Any]:
        """Get comprehensive processor information."""
        return {
            'config': {
                'target_size': self.config.target_size,
                'channels': self.config.channels,
                'normalize_range': self.config.normalize_range,
                'max_cache_size': self.config.max_cache_size
            },
            'statistics': self.statistics,
            'cache_info': {
                'current_size': len(self._image_cache),
                'reference_images': len(self._reference_images)
            },
            'available_images': len(self.list_available_images()) if self._available_images else 0,
            'skimage_sources': len(self.SKIMAGE_SOURCES)
        }


def create_config_from_args(args) -> ImageProcessorConfig:
    """Create configuration from CLI arguments."""
    return ImageProcessorConfig(
        image_folder=args.image_folder,
        target_size=tuple(args.target_size),
        channels=args.channels,
        random_select=not args.no_random,
        recursive=args.recursive,
        max_cache_size=args.cache_size
    )


def main():
    """Main entry point for standalone usage."""
    parser = argparse.ArgumentParser(
        description="Professional Image Processor for Federated Learning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Core configuration
    parser.add_argument("--image-folder", type=str, help="Path to image folder")
    parser.add_argument("--image-source", type=str, help="Specific image file or skimage source")
    parser.add_argument("--target-size", type=int, nargs=2, default=[32, 32],
                       help="Target image size (height width)")
    parser.add_argument("--channels", type=int, choices=[1, 3], default=3,
                       help="Number of output channels")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"],
                       help="Device for tensor operations")
    
    # Behavior options
    parser.add_argument("--no-random", action="store_true", help="Disable random selection")
    parser.add_argument("--no-recursive", dest="recursive", action="store_false", default=True,
                       help="Disable recursive folder scanning")
    parser.add_argument("--cache-size", type=int, default=100, help="Maximum cache size")
    
    # Actions
    parser.add_argument("--list-images", action="store_true", help="List available images")
    parser.add_argument("--show-info", action="store_true", help="Show processor information")
    parser.add_argument("--save-comparison", type=str, help="Save comparison figure")
    parser.add_argument("--set-reference", type=str, nargs=2, metavar=("NAME", "PATH"),
                       help="Set reference image")
    parser.add_argument("--compare-with", type=str, help="Compare with reference image")
    parser.add_argument("--list-references", action="store_true", help="List reference images")
    
    args = parser.parse_args()
    
    try:
        processor = ImageProcessor(create_config_from_args(args))
        
        if args.set_reference:
            name, path = args.set_reference
            processor.set_reference_image(name, path)
        elif args.list_references:
            refs = processor.list_reference_images()
            logger.info(f"References ({len(refs)}): {refs}")
        elif args.list_images:
            images = processor.list_available_images()
            logger.info(f"Available images ({len(images)})")
            for img in images[:10]:  # Show first 10
                logger.info(f"  {img}")
            if len(images) > 10:
                logger.info(f"  ... and {len(images) - 10} more")
        elif args.show_info:
            info = processor.get_info()
            for section, data in info.items():
                logger.info(f"{section}: {data}")
        else:
            # Process image
            if args.compare_with:
                original, tensor, reconstructed, comparison = processor.process_and_compare(
                    args.image_source, args.compare_with, args.device, args.save_comparison)
                logger.info(f"Comparison: {comparison}")
            else:
                original, tensor, reconstructed = processor.process_and_display(
                    args.image_source, args.device, args.save_comparison)
                comparison = processor.compare_images(original, reconstructed)
                logger.info(f"Quality: {comparison}")
            
            # Show statistics
            stats = processor.statistics
            logger.info(f"Stats: {stats}")
    
    except Exception as e:
        logger.error(f"Error: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
