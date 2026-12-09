/// Repeats the training preprocessing (`_load_resize` in `domainshift/prepare.py`) on the phone: apply the EXIF
/// orientation, convert to RGB, take the centre square and shrink it with Pillow's antialiased bicubic filter.
///
/// The resampling is a port of Pillow's `Resample.c` including its 22-bit fixed-point arithmetic, so the pixels are
/// identical to the ones the model was trained and evaluated on (checked byte for byte in `test/preprocess_test.dart`).
/// A plain bilinear or nearest-neighbour shrink of a large phone photo would alias and change the model's output.
///
/// Adapted from Pillow (https://github.com/python-pillow/Pillow, src/libImaging/Resample.c).
/// Copyright © 1997-2011 by Secret Labs AB, © 1995-2011 by Fredrik Lundh and contributors,
/// © 2010 by Jeffrey A. Clark and contributors. MIT-CMU License: see THIRD_PARTY_NOTICES.md.
library;

import 'dart:math' as math;
import 'dart:typed_data';

import 'package:image/image.dart' as img;

/// Packed 8-bit RGB pixels, row by row.
class RgbImage {
  const RgbImage(this.width, this.height, this.pixels);

  final int width;
  final int height;
  final Uint8List pixels;
}

/// Decodes a photo file (JPEG, PNG, ...) with its EXIF orientation applied.
RgbImage decodePhoto(Uint8List bytes) {
  img.Image? image;
  try {
    image = img.decodeImage(bytes);
  } catch (_) {
    image = null;
  }
  if (image == null) {
    throw const FormatException('This file is not a supported image.');
  }
  image = img.bakeOrientation(image); // no-op for JPEG: the decoder has already applied the orientation
  if (image.format != img.Format.uint8 || image.numChannels != 3 || image.hasPalette) {
    image = image.convert(format: img.Format.uint8, numChannels: 3);
  }
  return RgbImage(image.width, image.height, image.getBytes(order: img.ChannelOrder.rgb));
}

/// `PIL.ImageOps.fit(image, (size, size), Image.BICUBIC, centering=(0.5, 0.5))`.
RgbImage centreSquare(RgbImage source, int size) {
  final w = source.width.toDouble(), h = source.height.toDouble();
  final cropW = math.min(w, h), cropH = math.min(w, h);
  final left = (w - cropW) * 0.5, top = (h - cropH) * 0.5;
  return resizeBicubic(source, size, size, left, top, left + cropW, top + cropH);
}

/// Decode + centre square + resize: the model input for a photo file.
RgbImage preparePhoto(Uint8List bytes, int size) => centreSquare(decodePhoto(bytes), size);

const int _precisionBits = 32 - 8 - 2;
const int _half = 1 << (_precisionBits - 1);

double _bicubic(double x) {
  const a = -0.5;
  if (x < 0) x = -x;
  if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1;
  if (x < 2) return (((x - 5) * x + 8) * x - 4) * a;
  return 0;
}

class _Coefficients {
  _Coefficients(this.ksize, int outSize)
      : bounds = Int32List(outSize * 2),
        weights = Int32List(outSize * ksize);

  final int ksize;
  final Int32List bounds; // (first input index, number of taps) per output index
  final Int32List weights; // fixed point, ksize per output index
}

/// `precompute_coeffs` + `normalize_coeffs_8bpc` of Pillow, for the input interval [in0, in1).
_Coefficients _coefficients(int inSize, double in0, double in1, int outSize) {
  final scale = (in1 - in0) / outSize;
  final filterScale = math.max(scale, 1.0);
  final support = 2.0 * filterScale; // bicubic support, widened when shrinking (antialiasing)
  final ksize = support.ceil() * 2 + 1;
  final result = _Coefficients(ksize, outSize);
  final raw = Float64List(ksize);
  for (var xx = 0; xx < outSize; xx++) {
    final center = in0 + (xx + 0.5) * scale;
    final ss = 1.0 / filterScale;
    var xmin = (center - support + 0.5).toInt();
    if (xmin < 0) xmin = 0;
    var xmax = (center + support + 0.5).toInt();
    if (xmax > inSize) xmax = inSize;
    final count = xmax - xmin;
    var total = 0.0;
    for (var x = 0; x < count; x++) {
      raw[x] = _bicubic((x + xmin - center + 0.5) * ss);
      total += raw[x];
    }
    for (var x = 0; x < count; x++) {
      final v = total != 0 ? raw[x] / total : raw[x];
      result.weights[xx * ksize + x] =
          v < 0 ? (-0.5 + v * (1 << _precisionBits)).toInt() : (0.5 + v * (1 << _precisionBits)).toInt();
    }
    result.bounds[xx * 2] = xmin;
    result.bounds[xx * 2 + 1] = count;
  }
  return result;
}

int _clip8(int v) {
  final shifted = v >> _precisionBits;
  return shifted < 0 ? 0 : (shifted > 255 ? 255 : shifted);
}

/// `Image.resize((outW, outH), Image.BICUBIC, box=(x0, y0, x1, y1))` for 8-bit RGB: a horizontal pass over the rows the
/// vertical pass needs, then the vertical pass.
RgbImage resizeBicubic(RgbImage source, int outW, int outH, double x0, double y0, double x1, double y1) {
  final needHorizontal = outW != source.width || x0 != 0 || x1 != outW;
  final needVertical = outH != source.height || y0 != 0 || y1 != outH;
  final horizontal = _coefficients(source.width, x0, x1, outW);
  final vertical = _coefficients(source.height, y0, y1, outH);
  var data = source.pixels;
  var width = source.width;
  var height = source.height;

  if (needHorizontal) {
    final firstRow = vertical.bounds[0];
    final lastRow = vertical.bounds[outH * 2 - 2] + vertical.bounds[outH * 2 - 1];
    for (var i = 0; i < outH; i++) {
      vertical.bounds[i * 2] -= firstRow;
    }
    final rows = lastRow - firstRow;
    final out = Uint8List(outW * rows * 3);
    for (var y = 0; y < rows; y++) {
      final rowStart = (y + firstRow) * width * 3;
      for (var xx = 0; xx < outW; xx++) {
        final count = horizontal.bounds[xx * 2 + 1];
        final first = xx * horizontal.ksize;
        var p = rowStart + horizontal.bounds[xx * 2] * 3;
        var r = _half, g = _half, b = _half;
        for (var k = 0; k < count; k++, p += 3) {
          final weight = horizontal.weights[first + k];
          r += data[p] * weight;
          g += data[p + 1] * weight;
          b += data[p + 2] * weight;
        }
        final o = (y * outW + xx) * 3;
        out[o] = _clip8(r);
        out[o + 1] = _clip8(g);
        out[o + 2] = _clip8(b);
      }
    }
    data = out;
    width = outW;
    height = rows;
  }

  if (needVertical) {
    final out = Uint8List(width * outH * 3);
    final stride = width * 3;
    for (var yy = 0; yy < outH; yy++) {
      final start = vertical.bounds[yy * 2];
      final count = vertical.bounds[yy * 2 + 1];
      final first = yy * vertical.ksize;
      for (var x = 0; x < width; x++) {
        var p = start * stride + x * 3;
        var r = _half, g = _half, b = _half;
        for (var k = 0; k < count; k++, p += stride) {
          final weight = vertical.weights[first + k];
          r += data[p] * weight;
          g += data[p + 1] * weight;
          b += data[p + 2] * weight;
        }
        final o = (yy * width + x) * 3;
        out[o] = _clip8(r);
        out[o + 1] = _clip8(g);
        out[o + 2] = _clip8(b);
      }
    }
    data = out;
    height = outH;
  }

  if (identical(data, source.pixels)) data = Uint8List.fromList(data);
  return RgbImage(width, height, data);
}
