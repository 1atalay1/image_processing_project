import 'dart:async';
import 'dart:ui' as ui;

import 'package:flutter/foundation.dart';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';

import 'classifier.dart';
import 'gate.dart';
import 'heatmap.dart';
import 'lesion_model.dart';
import 'model_info.dart';
import 'ood.dart';
import 'preprocess.dart';

/// One analysed photo.
class Analysis {
  Analysis(Prediction this.prediction, this.image, ui.Image this.heatmap, this.preprocessing, [this.ood])
      : stoppedByGate = null;

  /// The lesion gate said no: the classifier was not run, so there are no scores and no heatmap.
  Analysis.notALesion(this.image, this.preprocessing, GateDecision this.stoppedByGate)
      : prediction = null,
        heatmap = null,
        ood = null;

  final Prediction? prediction;
  final ui.Image image; // exactly what the model saw
  final ui.Image? heatmap;
  final Duration preprocessing;
  final GateDecision? stoppedByGate;

  /// Energy-score check, used only by builds without a lesion gate; null when the model has no calibrated threshold.
  final OodDecision? ood;

  bool get rejected => ood != null && !ood!.accepted;

  void dispose() {
    image.dispose();
    heatmap?.dispose();
  }
}

RgbImage _prepareInBackground((Uint8List, int) job) => preparePhoto(job.$1, job.$2);

Future<ui.Image> _toImage(Uint8List rgba, int size) {
  final done = Completer<ui.Image>();
  ui.decodeImageFromPixels(rgba, size, size, ui.PixelFormat.rgba8888, done.complete);
  return done.future;
}

class HomePage extends StatefulWidget {
  const HomePage({super.key, required this.loadModel});

  final Future<LesionModel> Function() loadModel;

  @override
  State<HomePage> createState() => HomePageState();
}

class HomePageState extends State<HomePage> {
  final _picker = ImagePicker();
  LesionModel? _model;
  SelfCheck? _selfCheck;
  Object? _loadError;
  Analysis? _analysis;
  String? _error;
  bool _busy = false;
  bool _showHeatmap = true;
  bool _showRejected = false; // the user asked to see the output for a photo that was not recognised as a lesion

  @override
  void initState() {
    super.initState();
    _start();
  }

  Future<void> _start() async {
    try {
      final model = await widget.loadModel();
      if (!mounted) return;
      setState(() => _model = model);
      SelfCheck check;
      try {
        check = await model.selfCheck();
      } catch (e) {
        check = SelfCheck(false, '$e');
      }
      if (!mounted) return;
      setState(() => _selfCheck = check);
      await _recoverLostPhoto();
    } catch (e) {
      if (mounted) setState(() => _loadError = e);
    }
  }

  /// Android may stop the app while the camera is open; the picture is handed over on restart.
  Future<void> _recoverLostPhoto() async {
    if (kIsWeb || defaultTargetPlatform != TargetPlatform.android) return;
    try {
      final lost = await _picker.retrieveLostData();
      final file = lost.file;
      if (file != null) await analyzeBytes(await file.readAsBytes());
    } catch (_) {
      // nothing to recover
    }
  }

  @override
  void dispose() {
    _model?.close();
    _analysis?.dispose();
    super.dispose();
  }

  Future<void> _pick(ImageSource source) async {
    try {
      // large photos are first reduced by the system (keeps decoding fast); the final resize repeats training exactly
      final file = await _picker.pickImage(source: source, maxWidth: 2048, maxHeight: 2048, imageQuality: 100);
      if (file != null) await analyzeBytes(await file.readAsBytes());
    } catch (e) {
      if (mounted) setState(() => _error = 'Could not open the photo: $e');
    }
  }

  /// Prepares one photo file and runs the model on it.
  Future<void> analyzeBytes(Uint8List bytes) async {
    final model = _model;
    if (model == null || _busy) return;
    setState(() {
      _busy = true;
      _error = null;
    });
    try {
      final size = model.info.inputSize;
      final watch = Stopwatch()..start();
      final rgb = await compute(_prepareInBackground, (bytes, size));
      final preprocessing = watch.elapsed;
      final image = await _toImage(toRgba(rgb.pixels), size);
      // first "is this a skin lesion?"; the six-class model runs only if the gate says yes
      final screened = await model.screen(rgb.pixels);
      final Analysis analysis;
      if (screened != null && !screened.accepted) {
        analysis = Analysis.notALesion(image, preprocessing, screened);
      } else {
        final prediction = await model.predict(rgb.pixels);
        // with a gate, the gate alone decides; the energy score is the fallback for builds without one
        final oodConfig = screened == null ? model.info.ood : null;
        final logits = prediction.logits;
        final ood = oodConfig == null || logits == null ? null : oodConfig.decide(logits);
        final heat = upsampleCam(prediction.cam, prediction.top, prediction.camHeight, prediction.camWidth, size);
        final heatmap = await _toImage(blendHeatmap(rgb.pixels, heat), size);
        analysis = Analysis(prediction, image, heatmap, preprocessing, ood);
      }
      if (!mounted) return;
      final previous = _analysis;
      setState(() {
        _analysis = analysis;
        _showRejected = false;
      });
      WidgetsBinding.instance.addPostFrameCallback((_) => previous?.dispose());
    } on FormatException catch (e) {
      if (mounted) setState(() => _error = e.message);
    } catch (e) {
      if (mounted) setState(() => _error = 'The photo could not be analysed: $e');
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Skin Lesion Classifier')),
      body: SafeArea(child: _body(context)),
    );
  }

  Widget _body(BuildContext context) {
    final model = _model;
    if (_loadError != null) return _LoadError(error: _loadError!);
    if (model == null) {
      return const Center(
        child: Column(mainAxisSize: MainAxisSize.min, children: [
          CircularProgressIndicator(),
          SizedBox(height: 16),
          Text('Loading the model…'),
        ]),
      );
    }
    final analysis = _analysis;
    return ListView(
      padding: const EdgeInsets.fromLTRB(16, 12, 16, 32),
      children: [
        const _Disclaimer(),
        if (model.info.placeholder) const _PlaceholderBanner(),
        _ModelCard(info: model.info, gate: model.gate, selfCheck: _selfCheck),
        const SizedBox(height: 12),
        Row(children: [
          Expanded(
            child: FilledButton.icon(
              onPressed: _busy ? null : () => _pick(ImageSource.camera),
              icon: const Icon(Icons.photo_camera),
              label: const Text('Take photo'),
            ),
          ),
          const SizedBox(width: 12),
          Expanded(
            child: FilledButton.tonalIcon(
              onPressed: _busy ? null : () => _pick(ImageSource.gallery),
              icon: const Icon(Icons.photo_library),
              label: const Text('Choose photo'),
            ),
          ),
        ]),
        const SizedBox(height: 8),
        Text(
          'Fill most of the frame with the lesion, in good light and in focus. Only the centre square is analysed, '
          'and the photo never leaves the phone.',
          style: Theme.of(context).textTheme.bodySmall,
        ),
        if (_busy) const Padding(padding: EdgeInsets.symmetric(vertical: 16), child: LinearProgressIndicator()),
        if (_error != null) _ErrorCard(message: _error!),
        if (analysis != null && analysis.stoppedByGate != null) ...[
          const SizedBox(height: 16),
          _ImagePanel(analysis: analysis, showHeatmap: false, onToggle: null),
          const SizedBox(height: 8),
          const _NotALesion(),
        ] else if (analysis != null && analysis.rejected && !_showRejected) ...[
          const SizedBox(height: 16),
          _ImagePanel(analysis: analysis, showHeatmap: false, onToggle: null),
          const SizedBox(height: 8),
          _Rejected(decision: analysis.ood!, onShowAnyway: () => setState(() => _showRejected = true)),
        ] else if (analysis != null) ...[
          const SizedBox(height: 16),
          if (analysis.rejected) const _RejectedBanner(),
          _ImagePanel(
            analysis: analysis,
            showHeatmap: _showHeatmap,
            onToggle: (value) => setState(() => _showHeatmap = value),
          ),
          const SizedBox(height: 8),
          _Results(info: model.info, analysis: analysis),
        ],
      ],
    );
  }
}

class _Disclaimer extends StatelessWidget {
  const _Disclaimer();

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    return Card(
      color: colors.tertiaryContainer,
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Icon(Icons.warning_amber_rounded, color: colors.onTertiaryContainer),
          const SizedBox(width: 12),
          Expanded(
            child: Text(
              'Research prototype, not a medical device. The model makes many mistakes, especially on photos unlike the '
              'ones it learned from. Never use it to diagnose skin cancer or to rule it out. If a spot worries you or '
              'changes, see a dermatologist.',
              style: TextStyle(color: colors.onTertiaryContainer),
            ),
          ),
        ]),
      ),
    );
  }
}

class _PlaceholderBanner extends StatelessWidget {
  const _PlaceholderBanner();

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    return Card(
      color: colors.errorContainer,
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Text(
          'UNTRAINED PLACEHOLDER MODEL: its outputs are meaningless. Copy the files exported by the Colab notebook '
          'into mobile/assets/model/ and rebuild the app.',
          style: TextStyle(color: colors.onErrorContainer, fontWeight: FontWeight.w600),
        ),
      ),
    );
  }
}

class _ModelCard extends StatelessWidget {
  const _ModelCard({required this.info, required this.gate, required this.selfCheck});

  final ModelInfo info;
  final GateInfo? gate;
  final SelfCheck? selfCheck;

  static String _percent(double value) => '${(100 * value).round()}%';

  /// Rounded down, so that 99.6% is never shown as 100%.
  static String _atLeast(double value) => '${(100 * value).floor()}%';

  static String _gateNote(GateInfo gate) {
    const first = 'A first check rejects photos that do not show a skin lesion, before the model classifies them.';
    final accepted = gate.lesionAccepted, healthy = gate.healthySkinRejected, objects = gate.objectsRejected;
    if (accepted == null || healthy == null || objects == null) return first;
    return '$first In tests it accepted ${_atLeast(accepted)} of lesion photos and rejected ${_atLeast(healthy)} of '
        'healthy skin photos and ${_atLeast(objects)} of everyday objects.';
  }

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final colors = Theme.of(context).colorScheme;
    final evaluation = info.evaluation;
    final melanoma = evaluation?.recall['MEL'];
    final check = selfCheck;
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Text('Model: ${info.recipeLabel}', style: text.titleSmall),
          const SizedBox(height: 4),
          Text(
            evaluation == null
                ? 'No test results are stored with this model.'
                : 'On PAD-UFES-20 smartphone photos (cross-validation on unseen patients) its balanced accuracy was '
                    '${_percent(evaluation.balancedAccuracy)} (95% CI ${_percent(evaluation.ciLow)}–'
                    '${_percent(evaluation.ciHigh)}).'
                    '${melanoma == null ? '' : ' It missed ${_percent(1 - melanoma)} of the melanomas.'}',
            style: text.bodySmall,
          ),
          if (gate != null) ...[
            const SizedBox(height: 4),
            Text(_gateNote(gate!), key: const Key('gate-note'), style: text.bodySmall),
          ] else if (info.ood != null) ...[
            const SizedBox(height: 4),
            Text(
              'Photos that do not look like skin lesion photos are rejected instead of classified'
              '${info.ood!.targetTpr == null ? '' : ' (tuned to accept ${_percent(info.ood!.targetTpr!)} of real lesion photos)'}.',
              key: const Key('ood-note'),
              style: text.bodySmall,
            ),
          ],
          const SizedBox(height: 8),
          Row(children: [
            Icon(
              check == null ? Icons.hourglass_top : (check.passed ? Icons.verified : Icons.error),
              size: 18,
              color: check == null ? colors.outline : (check.passed ? colors.primary : colors.error),
            ),
            const SizedBox(width: 6),
            Expanded(
              child: Text(
                check == null
                    ? 'Checking the model on this phone…'
                    : check.passed
                        ? 'Self-check passed: this phone reproduces the Python outputs.'
                        : 'Self-check FAILED (${check.detail}). Do not rely on the outputs.',
                style: text.bodySmall?.copyWith(color: check != null && !check.passed ? colors.error : null),
              ),
            ),
          ]),
        ]),
      ),
    );
  }
}

class _ImagePanel extends StatelessWidget {
  const _ImagePanel({required this.analysis, required this.showHeatmap, required this.onToggle});

  final Analysis analysis;
  final bool showHeatmap;
  final ValueChanged<bool>? onToggle; // null: no heatmap switch

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    return Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
      Center(
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 360),
          child: AspectRatio(
            aspectRatio: 1,
            child: ClipRRect(
              borderRadius: BorderRadius.circular(12),
              child: RawImage(
                image: showHeatmap ? analysis.heatmap : analysis.image,
                fit: BoxFit.cover,
                filterQuality: FilterQuality.medium,
              ),
            ),
          ),
        ),
      ),
      if (onToggle != null)
        SwitchListTile(
          contentPadding: EdgeInsets.zero,
          title: const Text('Show where the model looked'),
          value: showHeatmap,
          onChanged: onToggle,
        )
      else
        const SizedBox(height: 8),
      if (showHeatmap)
        Text(
          'Yellow to red marks the regions that raised the score of the top class (class activation map). It is not an '
          'outline of the lesion.',
          style: text.bodySmall,
        ),
    ]);
  }
}

class _Results extends StatelessWidget {
  const _Results({required this.info, required this.analysis});

  final ModelInfo info;
  final Analysis analysis;

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final scores = analysis.prediction!.probabilities;
    final order = List<int>.generate(scores.length, (i) => i)..sort((a, b) => scores[b].compareTo(scores[a]));
    final top = info.classes[order.first];
    return Card(
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Text('Model output', style: text.titleMedium),
          const SizedBox(height: 6),
          Text('Highest score: ${top.name}',
              key: const Key('top-class'), style: text.titleLarge?.copyWith(fontWeight: FontWeight.w700)),
          Text(
            'The model always picks one of six classes, even for healthy skin or another condition. A score is not the '
            'probability that you have a disease.',
            style: text.bodySmall,
          ),
          const SizedBox(height: 12),
          for (final i in order)
            _ScoreRow(skinClass: info.classes[i], score: scores[i], highlight: i == order.first),
          const SizedBox(height: 8),
          Text(
            'Prepared in ${analysis.preprocessing.inMilliseconds} ms · model ran in '
            '${analysis.prediction!.inferenceTime.inMilliseconds} ms · on this phone',
            style: text.bodySmall,
          ),
        ]),
      ),
    );
  }
}

/// Shown when the lesion gate did not find a skin lesion; the photo was not classified.
class _NotALesion extends StatelessWidget {
  const _NotALesion();

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final colors = Theme.of(context).colorScheme;
    return Card(
      key: const Key('gate-rejected'),
      color: colors.errorContainer,
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Row(children: [
            Icon(Icons.block, color: colors.onErrorContainer),
            const SizedBox(width: 8),
            Expanded(
              child: Text('No skin lesion found in this photo',
                  style: text.titleMedium?.copyWith(color: colors.onErrorContainer, fontWeight: FontWeight.w700)),
            ),
          ]),
          const SizedBox(height: 8),
          Text(
            'The photo was not classified. Take a sharp close-up of the spot on the skin, filling most of the frame, '
            'in good light.',
            style: text.bodyMedium?.copyWith(color: colors.onErrorContainer),
          ),
          const SizedBox(height: 6),
          Text(
            'This does not mean the skin is healthy. If a spot worries you or changes, see a dermatologist.',
            style: text.bodySmall?.copyWith(color: colors.onErrorContainer),
          ),
        ]),
      ),
    );
  }
}

/// Shown instead of the scores when the energy score says the photo is not like the lesion photos (no gate).
class _Rejected extends StatelessWidget {
  const _Rejected({required this.decision, required this.onShowAnyway});

  final OodDecision decision;
  final VoidCallback onShowAnyway;

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final colors = Theme.of(context).colorScheme;
    return Card(
      key: const Key('ood-rejected'),
      color: colors.errorContainer,
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
          Row(children: [
            Icon(Icons.block, color: colors.onErrorContainer),
            const SizedBox(width: 8),
            Expanded(
              child: Text('Invalid image: not a skin lesion photo',
                  style: text.titleMedium?.copyWith(color: colors.onErrorContainer, fontWeight: FontWeight.w700)),
            ),
          ]),
          const SizedBox(height: 8),
          Text(
            'This photo does not look like the close-up skin lesion photos the model learned from, so no result is '
            'shown. Take a sharp close-up of the spot on the skin, filling most of the frame, in good light.',
            style: text.bodyMedium?.copyWith(color: colors.onErrorContainer),
          ),
          const SizedBox(height: 6),
          Text(
            'Recognition score ${decision.score.toStringAsFixed(2)}, needs at least '
            '${decision.threshold.toStringAsFixed(2)}.',
            style: text.bodySmall?.copyWith(color: colors.onErrorContainer),
          ),
          Align(
            alignment: Alignment.centerRight,
            child: TextButton(onPressed: onShowAnyway, child: const Text('Show the model output anyway')),
          ),
        ]),
      ),
    );
  }
}

class _RejectedBanner extends StatelessWidget {
  const _RejectedBanner();

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    return Card(
      color: colors.errorContainer,
      child: Padding(
        padding: const EdgeInsets.all(10),
        child: Text(
          'Not recognised as a skin lesion photo. The output below is almost certainly meaningless.',
          style: TextStyle(color: colors.onErrorContainer, fontWeight: FontWeight.w600),
        ),
      ),
    );
  }
}

class _ScoreRow extends StatelessWidget {
  const _ScoreRow({required this.skinClass, required this.score, required this.highlight});

  final SkinClass skinClass;
  final double score;
  final bool highlight;

  @override
  Widget build(BuildContext context) {
    final text = Theme.of(context).textTheme;
    final weight = highlight ? FontWeight.w700 : FontWeight.w400;
    return Padding(
      key: Key('score-${skinClass.code}'),
      padding: const EdgeInsets.symmetric(vertical: 5),
      child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
        Row(children: [
          Expanded(child: Text('${skinClass.name} · ${skinClass.code}', style: text.bodyMedium?.copyWith(fontWeight: weight))),
          Text('${(100 * score).toStringAsFixed(1)}%', style: text.bodyMedium?.copyWith(fontWeight: weight)),
        ]),
        const SizedBox(height: 3),
        LinearProgressIndicator(value: score.clamp(0.0, 1.0), minHeight: 6, borderRadius: BorderRadius.circular(3)),
        Text(skinClass.category, style: text.labelSmall),
      ]),
    );
  }
}

class _ErrorCard extends StatelessWidget {
  const _ErrorCard({required this.message});

  final String message;

  @override
  Widget build(BuildContext context) {
    final colors = Theme.of(context).colorScheme;
    return Card(
      color: colors.errorContainer,
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Text(message, style: TextStyle(color: colors.onErrorContainer)),
      ),
    );
  }
}

class _LoadError extends StatelessWidget {
  const _LoadError({required this.error});

  final Object error;

  @override
  Widget build(BuildContext context) {
    final missing = error is ModelNotBundled;
    return Padding(
      padding: const EdgeInsets.all(24),
      child: Column(mainAxisAlignment: MainAxisAlignment.center, children: [
        const Icon(Icons.info_outline, size: 48),
        const SizedBox(height: 16),
        Text(
          missing ? 'No model in this build' : 'The model could not be loaded',
          style: Theme.of(context).textTheme.titleLarge,
          textAlign: TextAlign.center,
        ),
        const SizedBox(height: 12),
        Text(
          missing
              ? 'Export the model with the Colab notebook (section 7), copy skin_lesion.onnx, model_info.json and '
                  'parity.json into mobile/assets/model/ and rebuild the app.'
              : '$error',
          textAlign: TextAlign.center,
        ),
      ]),
    );
  }
}
