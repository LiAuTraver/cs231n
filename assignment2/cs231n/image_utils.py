from __future__ import print_function
import tempfile
import os
import urllib.parse
import urllib.error
import urllib.request
from PIL import Image
from imageio import imread
import numpy as np
from builtins import range
from future import standard_library

standard_library.install_aliases()


"""
Utility functions used for viewing and processing images.
"""


def blur_image(X):
  """
  A very gentle image blurring operation, to be used as a regularizer for
  image generation.

  Inputs:
  - X: Image data of shape (N, 3, H, W)

  Returns:
  - X_blur: Blurred version of X, of shape (N, 3, H, W)
  """
  from .fast_layers import conv_forward_fast

  w_blur = np.zeros((3, 3, 3, 3))
  b_blur = np.zeros(3)
  blur_param = {"stride": 1, "pad": 1}
  for i in range(3):
    w_blur[i, i] = np.asarray([[1, 2, 1], [2, 188, 2], [1, 2, 1]], dtype=np.float32)
  w_blur /= 200.0
  return conv_forward_fast(X, w_blur, b_blur, blur_param)[0]


SQUEEZENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
SQUEEZENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image(img):
  """Preprocess an image for squeezenet.

  Subtracts the pixel mean and divides by the standard deviation.
  """
  return (img.astype(np.float32) / 255.0 - SQUEEZENET_MEAN) / SQUEEZENET_STD


def deprocess_image(img, rescale=False):
  """Undo preprocessing on an image and convert back to uint8."""
  img = img * SQUEEZENET_STD + SQUEEZENET_MEAN
  if rescale:
    vmin, vmax = img.min(), img.max()
    img = (img - vmin) / (vmax - vmin)
  return np.clip(255 * img, 0.0, 255.0).astype(np.uint8)


def image_from_url(url, useProxy=True):
  """
  Read an image from a URL. Returns a numpy array with the pixel data.
  We write the image to a temporary file then read it back. Kinda gross.

  ---
  Notes: Modified by me to use proxy otherwise cannot download pics.
  """
  # Configure proxy
  if useProxy:
    proxy_handler = urllib.request.ProxyHandler(
      {
        "http": "http://localhost:10809",
        "https": "http://localhost:10809",
        "socks": "socks5://localhost:10808",
      }
    )
    opener = urllib.request.build_opener(proxy_handler)
    urllib.request.install_opener(opener)

  try:
    f = urllib.request.urlopen(url)
    _, fname = tempfile.mkstemp()
    with open(fname, "wb") as ff:
      ff.write(f.read())
    img = imread(fname)
    # os.remove(fname)
    return img
  except urllib.error.HTTPError as e:
    print("HTTP Error: ", e.code, url)
  except urllib.error.URLError as e:
    print("URL Error: ", e.reason, url)


def load_image(filename, size=None):
  """Load and resize an image from disk.

  Inputs:
  - filename: path to file
  - size: size of shortest dimension after rescaling
  """
  img = imread(filename)
  if size is not None:
    orig_shape = np.array(img.shape[:2])
    min_idx = np.argmin(orig_shape)
    scale_factor = float(size) / orig_shape[min_idx]
    new_shape = (orig_shape * scale_factor).astype(int)
    # TODO: the width, height values are currently flipped here, and we should
    # change the resampling method to BILINEAR to match the torch implementation
    img = np.array(Image.fromarray(img).resize(new_shape, resample=Image.NEAREST))  # type: ignore
  return img
