# Third-party code, models and data

Everything in `domainshift/`, `scripts/`, `tests/`, `ceng471/` and `mobile/lib/` is part of this project, except where
listed here.

## Adapted code

**Pillow**: `mobile/lib/src/preprocess.dart` is a Dart port of the resampling in `src/libImaging/Resample.c`
(<https://github.com/python-pillow/Pillow>), so that the phone resizes photos exactly like the training pipeline.

```
The Python Imaging Library (PIL) is

    Copyright © 1997-2011 by Secret Labs AB
    Copyright © 1995-2011 by Fredrik Lundh and contributors

Pillow is the friendly PIL fork. It is

    Copyright © 2010 by Jeffrey A. Clark and contributors

Like PIL, Pillow is licensed under the open source MIT-CMU License:

By obtaining, using, and/or copying this software and/or its associated
documentation, you agree that you have read, understood, and will comply
with the following terms and conditions:

Permission to use, copy, modify and distribute this software and its
documentation for any purpose and without fee is hereby granted,
provided that the above copyright notice appears in all copies, and that
both that copyright notice and this permission notice appear in supporting
documentation, and that the name of Secret Labs AB or the author not be
used in advertising or publicity pertaining to distribution of the software
without specific, written prior permission.

SECRET LABS AB AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS
SOFTWARE, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS.
IN NO EVENT SHALL SECRET LABS AB OR THE AUTHOR BE LIABLE FOR ANY SPECIAL,
INDIRECT OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM
LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE
OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR
PERFORMANCE OF THIS SOFTWARE.
```

## Pretrained models

* EfficientNet-B0 and MobileNetV3-Small architectures and ImageNet weights from **torchvision**
  (<https://github.com/pytorch/vision>, BSD 3-Clause). The weights were trained further in this project; the exported
  files in `mobile/assets/model/` contain the resulting models.

## Libraries used (not modified)

| component | licence |
|---|---|
| PyTorch, torchvision | BSD-style / BSD 3-Clause |
| NumPy, pandas, scikit-learn | BSD 3-Clause |
| Pillow | MIT-CMU |
| Matplotlib | Matplotlib licence (PSF-based) |
| ONNX / ONNX Runtime (`onnxruntime-android` in the app) | Apache-2.0 / MIT |
| Flutter and Dart | BSD 3-Clause |
| flutter_onnxruntime | MIT |
| image (Dart) | MIT |
| image_picker, path_provider, crypto (Flutter / Dart team) | BSD-style |

## Dataset images inside this repository

The datasets themselves are not included. A few example images from them are, cropped, resized, augmented, degraded or
overlaid with heatmaps:

* **PAD-UFES-20** (A. G. C. Pacheco et al., CC BY 4.0, <https://data.mendeley.com/datasets/zr7vgbcyr2/1>):
  `ceng471/demo/*.jpg`, the app screenshots `ceng471/figures/app_*.png`, and the smartphone examples in
  `ceng471/figures/`, `result/` and the course documents.
* **ISIC 2019** (HAM10000 by P. Tschandl et al., BCN_20000 by C. Hernández-Pérez et al., MSK by N. C. F. Codella et al.;
  CC BY-NC 4.0, non-commercial use only, <https://challenge.isic-archive.com/landing/2019/>): the dermoscopic examples in
  `ceng471/figures/`, `result/` and the course documents.

## Datasets

Their terms:

| dataset | terms |
|---|---|
| ISIC 2019 (HAM10000, BCN_20000, MSK) | CC BY-NC 4.0 |
| PAD-UFES-20 | CC BY 4.0 |
| MILK10k (lesion gate) | CC BY-NC 4.0 |
| 11k Hands (lesion gate) | reasonable academic fair use (M. Afifi) |
| FairFace (lesion gate) | CC BY 4.0 |
| COCO (lesion gate) | annotations CC BY 4.0; images under Flickr terms |
| Imagenette (gate test only) | repository Apache-2.0; images under ImageNet terms |
| TensorFlow flower photos (gate test only) | licence not stated on the dataset page |

Full citations are in the reference list of the report (`ceng471/report/`).
