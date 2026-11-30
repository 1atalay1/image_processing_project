/// Turns the class activation map into a heatmap drawn over the analysed image.
library;

import 'dart:math' as math;
import 'dart:typed_data';

/// The map of class [classIndex] from [cam] ([classes, h, w] flattened), upsampled bilinearly to size × size (the same
/// sampling as the Grad-CAM code, `align_corners=False`) and scaled to 0..1 by its maximum.
Float32List upsampleCam(Float32List cam, int classIndex, int h, int w, int size) {
  final offset = classIndex * h * w;
  final out = Float32List(size * size);
  var top = 0.0;
  for (var y = 0; y < size; y++) {
    final sy = ((y + 0.5) * h / size - 0.5).clamp(0.0, h - 1.0);
    final y0 = sy.floor(), y1 = math.min(y0 + 1, h - 1);
    final fy = sy - y0;
    for (var x = 0; x < size; x++) {
      final sx = ((x + 0.5) * w / size - 0.5).clamp(0.0, w - 1.0);
      final x0 = sx.floor(), x1 = math.min(x0 + 1, w - 1);
      final fx = sx - x0;
      final upper = cam[offset + y0 * w + x0] * (1 - fx) + cam[offset + y0 * w + x1] * fx;
      final lower = cam[offset + y1 * w + x0] * (1 - fx) + cam[offset + y1 * w + x1] * fx;
      final v = upper * (1 - fy) + lower * fy;
      out[y * size + x] = v;
      if (v > top) top = v;
    }
  }
  if (top > 0) {
    for (var i = 0; i < out.length; i++) {
      out[i] = out[i] / top;
    }
  }
  return out;
}

Uint8List toRgba(Uint8List rgb) {
  final out = Uint8List(rgb.length ~/ 3 * 4);
  for (var i = 0, o = 0; i < rgb.length; i += 3, o += 4) {
    out[o] = rgb[i];
    out[o + 1] = rgb[i + 1];
    out[o + 2] = rgb[i + 2];
    out[o + 3] = 255;
  }
  return out;
}

/// RGBA pixels of the image with a yellow-to-red layer where the evidence is strong; weak evidence stays clear.
Uint8List blendHeatmap(Uint8List rgb, Float32List heat, {double maxAlpha = 0.65}) {
  final out = toRgba(rgb);
  for (var i = 0; i < heat.length; i++) {
    final strength = ((heat[i] - 0.2) / 0.8).clamp(0.0, 1.0);
    if (strength == 0) continue;
    final alpha = maxAlpha * strength;
    final green = 220 * (1 - strength); // yellow (weak) to red (strong)
    final o = i * 4;
    out[o] = (out[o] * (1 - alpha) + 255 * alpha).round();
    out[o + 1] = (out[o + 1] * (1 - alpha) + green * alpha).round();
    out[o + 2] = (out[o + 2] * (1 - alpha)).round();
  }
  return out;
}
