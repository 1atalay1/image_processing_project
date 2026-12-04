/// Rejects photos that do not look like the lesion photos the model learned from (energy score of the logits).
///
/// The softmax always shares 100% among the six classes, so even a photo of a cup can get a 90% "top class". The energy
/// score keeps the size of the logits, which is large for familiar photos and smaller for unrelated ones:
///   score = T · logsumexp(logits / T)          (accept when score ≥ threshold)
/// The threshold comes from `model_info.json` ("ood"), written by `python -m domainshift.ood calibrate`.
library;

import 'dart:math' as math;

/// The "ood" block of model_info.json.
class OodConfig {
  const OodConfig({
    required this.score,
    required this.threshold,
    this.temperature = 1.0,
    this.targetTpr,
    this.onnxSha256,
  });

  final String score; // energy | msp
  final double threshold;
  final double temperature;
  final double? targetTpr;
  final String? onnxSha256; // the model file the threshold was calibrated for

  static const scores = ['energy', 'msp'];

  static OodConfig? fromJson(Map<String, dynamic>? json) {
    if (json == null) return null;
    final score = json['score'] as String? ?? 'energy';
    if (!scores.contains(score)) throw FormatException('unknown OOD score "$score"');
    final temperature = (json['temperature'] as num?)?.toDouble() ?? 1.0;
    if (temperature <= 0) throw const FormatException('OOD temperature must be positive');
    return OodConfig(
      score: score,
      threshold: (json['threshold'] as num).toDouble(),
      temperature: temperature,
      targetTpr: (json['target_tpr'] as num?)?.toDouble(),
      onnxSha256: json['onnx_sha256'] as String?,
    );
  }

  /// The score of one image; higher means more like the training photos.
  double scoreOf(List<double> logits) => switch (score) {
        'msp' => maxSoftmax(logits),
        _ => energyScore(logits, temperature: temperature),
      };

  OodDecision decide(List<double> logits) {
    final value = scoreOf(logits);
    // NaN (a broken output) is never accepted
    return OodDecision(accepted: value >= threshold, score: value, threshold: threshold);
  }
}

class OodDecision {
  const OodDecision({required this.accepted, required this.score, required this.threshold});

  final bool accepted;
  final double score;
  final double threshold;
}

double _logSumExp(List<double> x) {
  final m = x.reduce(math.max);
  if (m.isInfinite) return m;
  var sum = 0.0;
  for (final v in x) {
    sum += math.exp(v - m);
  }
  return m + math.log(sum);
}

/// T · logsumexp(logits / T), the negative free energy.
double energyScore(List<double> logits, {double temperature = 1.0}) {
  if (logits.isEmpty) throw ArgumentError('no logits');
  return temperature * _logSumExp([for (final v in logits) v / temperature]);
}

/// Largest softmax probability.
double maxSoftmax(List<double> logits) {
  if (logits.isEmpty) throw ArgumentError('no logits');
  return math.exp(logits.reduce(math.max) - _logSumExp(logits));
}
