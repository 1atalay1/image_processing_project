import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:skin_lesion_app/src/preprocess.dart';

/// The reference images in test/golden/ are produced by the training code itself (tool/make_goldens.py).
void main() {
  final meta = jsonDecode(File('test/golden/cases.json').readAsStringSync()) as Map<String, dynamic>;
  final size = meta['size'] as int;

  for (final entry in (meta['cases'] as List).cast<Map<String, dynamic>>()) {
    final name = entry['name'] as String;
    final tolerance = entry['tolerance'] as int;
    test('$name matches the Pillow preprocessing of training', () {
      final bytes = File('test/golden/${entry['file'] ?? '$name.png'}').readAsBytesSync();
      final decoded = decodePhoto(bytes);
      expect([decoded.width, decoded.height], [entry['width'], entry['height']], reason: 'EXIF orientation');
      final actual = centreSquare(decoded, size);
      final expected = decodePhoto(File('test/golden/$name.expected.png').readAsBytesSync());
      expect(actual.pixels.length, expected.pixels.length);
      var largest = 0;
      var total = 0;
      for (var i = 0; i < actual.pixels.length; i++) {
        final d = (actual.pixels[i] - expected.pixels[i]).abs();
        if (d > largest) largest = d;
        total += d;
      }
      if (tolerance == 0) {
        expect(largest, 0, reason: 'must be identical to Pillow');
      } else {
        // JPEG decoding itself differs slightly between libraries; the mean error must stay tiny
        expect(total / actual.pixels.length, lessThan(tolerance));
      }
    });
  }

  test('a file that is not an image is rejected', () {
    expect(() => decodePhoto(Uint8List.fromList([1, 2, 3, 4])), throwsFormatException);
  });
}
