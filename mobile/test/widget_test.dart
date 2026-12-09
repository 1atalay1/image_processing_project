import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:skin_lesion_app/main.dart';
import 'package:skin_lesion_app/src/classifier.dart';
import 'package:skin_lesion_app/src/gate.dart';
import 'package:skin_lesion_app/src/home_page.dart';
import 'package:skin_lesion_app/src/lesion_model.dart';
import 'package:skin_lesion_app/src/model_info.dart';
import 'package:skin_lesion_app/src/ood.dart';

const _info = ModelInfo(
  placeholder: false,
  recipeLabel: 'Aug + fine-tune (k=50)',
  arch: 'efficientnet_b0',
  inputSize: 256,
  onnxSha256: 'abc',
  classes: [
    SkinClass('AK', 'Actinic keratosis', 'pre-cancerous'),
    SkinClass('BCC', 'Basal cell carcinoma', 'cancer'),
    SkinClass('MEL', 'Melanoma', 'cancer'),
    SkinClass('NV', 'Melanocytic nevus (mole)', 'benign'),
    SkinClass('SCC', 'Squamous cell carcinoma', 'cancer'),
    SkinClass('BKL', 'Benign keratosis-like lesion', 'benign'),
  ],
  evaluation: RecipeEvaluation(balancedAccuracy: 0.54, ciLow: 0.51, ciHigh: 0.57, recall: {'MEL': 0.73}),
  ood: OodConfig(score: 'energy', threshold: 3.0, targetTpr: 0.95),
);

// energy = logsumexp: about 4.9 (a lesion-like photo) and 2.0 (an unrelated photo); the threshold above is 3.0
const _lesionLogits = [2.0, 4.6, 1.0, 3.0, 1.2, 0.8];
const _unrelatedLogits = [0.1, 0.3, 0.0, 0.2, 0.0, 0.0];

class _FakeModel implements LesionModel {
  _FakeModel([this.logits = _lesionLogits]);

  final List<double> logits;
  Uint8List? lastInput;
  int predictions = 0;

  @override
  ModelInfo get info => _info;

  @override
  GateInfo? get gate => null;

  @override
  Future<GateDecision?> screen(Uint8List rgb) async => null;

  @override
  Future<Prediction> predict(Uint8List rgb) async {
    lastInput = rgb;
    predictions++;
    final cam = Float32List(6 * 7 * 7)..[1 * 49 + 24] = 5; // BCC: evidence in the centre
    return Prediction(
        Float32List.fromList([0.1, 0.55, 0.05, 0.2, 0.06, 0.04]), cam, 7, 7, const Duration(milliseconds: 12),
        logits: Float32List.fromList(logits));
  }

  @override
  Future<SelfCheck> selfCheck() async => const SelfCheck(true, 'ok');

  @override
  Future<void> close() async {}
}

class _UncalibratedModel extends _FakeModel {
  _UncalibratedModel() : super(_unrelatedLogits);

  @override
  ModelInfo get info => ModelInfo(
        placeholder: false,
        recipeLabel: _info.recipeLabel,
        arch: _info.arch,
        inputSize: _info.inputSize,
        onnxSha256: _info.onnxSha256,
        classes: _info.classes,
      );
}

/// A model with a lesion gate that gives every photo the same lesion probability.
class _GatedModel extends _FakeModel {
  _GatedModel(this.probability, [super.logits]);

  final double probability;

  @override
  GateInfo get gate => const GateInfo(
      threshold: 0.3, onnxSha256: 'g', lesionAccepted: 0.986, healthySkinRejected: 0.962, objectsRejected: 0.9996);

  @override
  Future<GateDecision?> screen(Uint8List rgb) async => GateDecision(probability, gate.threshold);
}

Uint8List _photo() {
  final image = img.Image(width: 400, height: 300);
  img.fill(image, color: img.ColorRgb8(200, 150, 130));
  img.fillCircle(image, x: 200, y: 150, radius: 50, color: img.ColorRgb8(90, 50, 40));
  return img.encodePng(image);
}

void main() {
  testWidgets('shows the warning and the model card, then the model output for a photo', (tester) async {
    tester.view.physicalSize = const Size(1080, 4000);
    tester.view.devicePixelRatio = 2.0;
    addTearDown(tester.view.reset);
    final model = _FakeModel();
    final home = GlobalKey<HomePageState>();
    await tester.pumpWidget(SkinLesionApp(loadModel: () async => model, homeKey: home));
    await tester.pumpAndSettle();

    expect(find.textContaining('not a medical device'), findsOneWidget);
    expect(find.textContaining('balanced accuracy was 54%'), findsOneWidget);
    expect(find.textContaining('missed 27% of the melanomas'), findsOneWidget);
    expect(find.textContaining('Self-check passed'), findsOneWidget);
    expect(find.textContaining('PLACEHOLDER'), findsNothing);
    expect(find.textContaining('accept 95% of real lesion photos'), findsOneWidget);
    expect(find.text('Take photo'), findsOneWidget);
    expect(find.text('Choose photo'), findsOneWidget);

    await tester.runAsync(() => home.currentState!.analyzeBytes(_photo()));
    await tester.pumpAndSettle();

    expect(model.lastInput, hasLength(256 * 256 * 3));
    expect(find.byKey(const Key('ood-rejected')), findsNothing);
    expect(find.text('Highest score: Basal cell carcinoma'), findsOneWidget);
    expect(find.text('55.0%'), findsOneWidget);
    for (final c in _info.classes) {
      expect(find.byKey(Key('score-${c.code}')), findsOneWidget);
    }
    // classes are listed from the highest score to the lowest
    final order = ['BCC', 'NV', 'AK', 'SCC', 'MEL', 'BKL'];
    final heights = [for (final code in order) tester.getTopLeft(find.byKey(Key('score-$code'))).dy];
    expect(heights, orderedEquals([...heights]..sort()));
    expect(find.byType(RawImage), findsOneWidget);
    expect(find.textContaining('class activation map'), findsOneWidget);
    await tester.tap(find.byType(Switch));
    await tester.pumpAndSettle();
    expect(find.textContaining('class activation map'), findsNothing);
  });

  testWidgets('a photo that is not a skin lesion is rejected instead of classified', (tester) async {
    tester.view.physicalSize = const Size(1080, 4000);
    tester.view.devicePixelRatio = 2.0;
    addTearDown(tester.view.reset);
    final home = GlobalKey<HomePageState>();
    await tester.pumpWidget(SkinLesionApp(loadModel: () async => _FakeModel(_unrelatedLogits), homeKey: home));
    await tester.pumpAndSettle();
    await tester.runAsync(() => home.currentState!.analyzeBytes(_photo()));
    await tester.pumpAndSettle();

    expect(find.byKey(const Key('ood-rejected')), findsOneWidget);
    expect(find.text('Invalid image: not a skin lesion photo'), findsOneWidget);
    expect(find.textContaining('needs at least 3.00'), findsOneWidget);
    expect(find.textContaining('Highest score'), findsNothing);
    expect(find.byKey(const Key('score-BCC')), findsNothing);
    expect(find.byType(Switch), findsNothing); // no heatmap for a rejected photo
    expect(find.byType(RawImage), findsOneWidget); // the photo itself is still shown

    await tester.tap(find.text('Show the model output anyway'));
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('ood-rejected')), findsNothing);
    expect(find.textContaining('almost certainly meaningless'), findsOneWidget);
    expect(find.text('Highest score: Basal cell carcinoma'), findsOneWidget);

    // the next photo is judged on its own again
    await tester.runAsync(() => home.currentState!.analyzeBytes(_photo()));
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('ood-rejected')), findsOneWidget);
  });

  testWidgets('the lesion gate stops a photo without a lesion before the classifier runs', (tester) async {
    tester.view.physicalSize = const Size(1080, 4000);
    tester.view.devicePixelRatio = 2.0;
    addTearDown(tester.view.reset);
    final home = GlobalKey<HomePageState>();
    final model = _GatedModel(0.02);
    await tester.pumpWidget(SkinLesionApp(loadModel: () async => model, homeKey: home));
    await tester.pumpAndSettle();
    // rates are rounded down, so 99.96% is never shown as 100%
    expect(find.textContaining('accepted 98% of lesion photos and rejected 96% of healthy skin photos and 99%'),
        findsOneWidget);
    expect(find.byKey(const Key('ood-note')), findsNothing); // the gate replaces the energy check

    await tester.runAsync(() => home.currentState!.analyzeBytes(_photo()));
    await tester.pumpAndSettle();
    expect(model.predictions, 0);
    expect(find.byKey(const Key('gate-rejected')), findsOneWidget);
    expect(find.text('No skin lesion found in this photo'), findsOneWidget);
    expect(find.textContaining('does not mean the skin is healthy'), findsOneWidget);
    expect(find.textContaining('Highest score'), findsNothing);
    expect(find.byType(Switch), findsNothing);
    expect(find.text('Show the model output anyway'), findsNothing);
    expect(find.byType(RawImage), findsOneWidget); // the photo itself is still shown
  });

  testWidgets('a photo the gate accepts is classified, without the energy check', (tester) async {
    tester.view.physicalSize = const Size(1080, 4000);
    tester.view.devicePixelRatio = 2.0;
    addTearDown(tester.view.reset);
    final home = GlobalKey<HomePageState>();
    final model = _GatedModel(0.97, _unrelatedLogits); // the energy score alone would reject these logits
    await tester.pumpWidget(SkinLesionApp(loadModel: () async => model, homeKey: home));
    await tester.pumpAndSettle();
    await tester.runAsync(() => home.currentState!.analyzeBytes(_photo()));
    await tester.pumpAndSettle();
    expect(model.predictions, 1);
    expect(find.byKey(const Key('gate-rejected')), findsNothing);
    expect(find.byKey(const Key('ood-rejected')), findsNothing);
    expect(find.text('Highest score: Basal cell carcinoma'), findsOneWidget);
  });

  testWidgets('without a calibrated threshold every photo gets a result', (tester) async {
    tester.view.physicalSize = const Size(1080, 4000);
    tester.view.devicePixelRatio = 2.0;
    addTearDown(tester.view.reset);
    final home = GlobalKey<HomePageState>();
    final model = _UncalibratedModel();
    await tester.pumpWidget(SkinLesionApp(loadModel: () async => model, homeKey: home));
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('ood-note')), findsNothing);
    await tester.runAsync(() => home.currentState!.analyzeBytes(_photo()));
    await tester.pumpAndSettle();
    expect(find.byKey(const Key('ood-rejected')), findsNothing);
    expect(find.text('Highest score: Basal cell carcinoma'), findsOneWidget);
  });

  testWidgets('an unreadable file shows an error instead of a result', (tester) async {
    final home = GlobalKey<HomePageState>();
    await tester.pumpWidget(SkinLesionApp(loadModel: () async => _FakeModel(), homeKey: home));
    await tester.pumpAndSettle();
    await tester.runAsync(() => home.currentState!.analyzeBytes(Uint8List.fromList([1, 2, 3])));
    await tester.pumpAndSettle();
    expect(find.text('This file is not a supported image.'), findsOneWidget);
    expect(find.textContaining('Highest score'), findsNothing);
  });

  testWidgets('explains how to add the model when it is not bundled', (tester) async {
    await tester.pumpWidget(SkinLesionApp(loadModel: () async => throw const ModelNotBundled()));
    await tester.pumpAndSettle();
    expect(find.text('No model in this build'), findsOneWidget);
    expect(find.textContaining('mobile/assets/model/'), findsOneWidget);
  });
}
