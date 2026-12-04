import 'dart:convert';
import 'dart:io';
import 'dart:math' as math;

import 'package:crypto/crypto.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:skin_lesion_app/src/model_info.dart';
import 'package:skin_lesion_app/src/ood.dart';

void main() {
  test('energy score is T * logsumexp(logits / T)', () {
    expect(energyScore([0, 0, 0, 0]), closeTo(math.log(4), 1e-12));
    expect(energyScore([1, 2, 3]), closeTo(math.log(math.exp(1) + math.exp(2) + math.exp(3)), 1e-12));
    // large logits do not overflow
    expect(energyScore([1000, 1000]), closeTo(1000 + math.log(2), 1e-9));
    // T = 2: 2 * log(e^0.5 + e^1.5)
    expect(energyScore([1, 3], temperature: 2), closeTo(2 * math.log(math.exp(0.5) + math.exp(1.5)), 1e-12));
    // shifting every logit shifts the energy (the softmax would not notice)
    expect(energyScore([5, 6, 7]) - energyScore([1, 2, 3]), closeTo(4, 1e-12));
    expect(maxSoftmax([5, 6, 7]), closeTo(maxSoftmax([1, 2, 3]), 1e-12));
  });

  test('max softmax probability', () {
    expect(maxSoftmax([0, 0]), closeTo(0.5, 1e-12));
    expect(maxSoftmax([0, math.log(3)]), closeTo(0.75, 1e-12));
  });

  test('the config accepts at the threshold and rejects below or on NaN', () {
    final config = OodConfig.fromJson({'score': 'energy', 'threshold': 2.0, 'temperature': 1.0})!;
    expect(config.decide([2.0, -1000]).accepted, isTrue); // score exactly 2
    expect(config.decide([1.9, -1000]).accepted, isFalse);
    expect(config.decide([double.nan, 1]).accepted, isFalse);
    final msp = OodConfig.fromJson({'score': 'msp', 'threshold': 0.7})!;
    expect(msp.decide([0, math.log(3)]).accepted, isTrue);
    expect(msp.decide([0, 0]).accepted, isFalse);
    expect(OodConfig.fromJson(null), isNull);
    expect(() => OodConfig.fromJson({'score': 'odin', 'threshold': 1}), throwsFormatException);
    expect(() => OodConfig.fromJson({'threshold': 1, 'temperature': 0}), throwsFormatException);
  });

  test('the bundled model has logits and a threshold calibrated for this exact file', () {
    final info = ModelInfo.parse(File('assets/model/model_info.json').readAsStringSync());
    final parity = ParityCase.parse(File('assets/model/parity.json').readAsStringSync());
    final sha = sha256.convert(File('assets/model/skin_lesion.onnx').readAsBytesSync()).toString();
    expect(info.onnxSha256, sha);
    final ood = info.ood;
    expect(ood, isNotNull);
    expect(ood!.onnxSha256, sha);
    expect(ood.score, 'energy');
    expect(ood.threshold.isFinite, isTrue);

    // softmax(logits) of the parity case reproduces the probabilities the model outputs
    final logits = parity.logits!;
    expect(logits, hasLength(info.classes.length));
    final lse = energyScore(logits);
    for (var i = 0; i < logits.length; i++) {
      expect(math.exp(logits[i] - lse), closeTo(parity.probabilities[i], 1e-5));
    }
    final raw = jsonDecode(File('assets/model/model_info.json').readAsStringSync()) as Map<String, dynamic>;
    expect((raw['ood'] as Map<String, dynamic>)['target_tpr'], 0.95);
  });
}
