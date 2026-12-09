/// Runs on an Android device or emulator with the model that is bundled in assets/model/:
///   `flutter test integration_test -d <device-id>`
library;

import 'dart:math';
import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:integration_test/integration_test.dart';
import 'package:skin_lesion_app/main.dart';
import 'package:skin_lesion_app/src/classifier.dart';
import 'package:skin_lesion_app/src/home_page.dart';

/// A drawn, grainy "skin" picture with or without a dark spot (no patient photo needed). A bundled lesion gate is
/// expected to accept the one with the spot and to reject the plain one; a flat one-colour drawing is not enough.
Uint8List _photo({bool spot = true}) {
  final image = img.Image(width: 1024, height: 768);
  for (final p in image) {
    final bx = p.x ~/ 3, by = p.y ~/ 3;
    final grain = ((bx * 73856093) ^ (by * 19349663)) % 29 - 14 + 14 * p.x ~/ 1024;
    var rgb = [200.0 + grain, 150.0 + grain, 125.0 + grain];
    if (spot) {
      final w = ((1.15 - sqrt(pow(p.x - 512, 2) + pow(p.y - 384, 2)) / 135) / 0.3).clamp(0.0, 1.0);
      final shade = ((bx * 83492791) ^ (by * 297121507)) % 31 - 15;
      const spotColour = [105, 65, 50];
      rgb = [for (var i = 0; i < 3; i++) rgb[i] * (1 - w) + (spotColour[i] + shade) * w];
    }
    p
      ..r = rgb[0].round()
      ..g = rgb[1].round()
      ..b = rgb[2].round();
  }
  return img.encodeJpg(image, quality: 92);
}

bool _hasGate() => find.byKey(const Key('gate-note'), skipOffstage: false).evaluate().isNotEmpty;

/// Generous: the first start on a slow emulator can take minutes while Android is still busy.
Future<void> _waitFor(WidgetTester tester, Finder finder, {Duration timeout = const Duration(minutes: 4)}) async {
  final end = DateTime.now().add(timeout);
  while (finder.evaluate().isEmpty) {
    if (DateTime.now().isAfter(end)) fail('timed out waiting for $finder');
    await tester.pump(const Duration(milliseconds: 200));
  }
}

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('the model on this device reproduces Python and analyses a photo', (tester) async {
    final home = GlobalKey<HomePageState>();
    await tester.pumpWidget(SkinLesionApp(homeKey: home));
    await _waitFor(tester, find.textContaining('Self-check'));
    expect(find.textContaining('Self-check passed'), findsOneWidget);
    final gated = _hasGate();

    // analyzeBytes completes after the result (or an error) is in the state
    await tester.runAsync(() => home.currentState!.analyzeBytes(_photo()));
    await tester.pump(const Duration(seconds: 1));
    expect(find.textContaining('could not'), findsNothing);

    // on a phone screen the results are below the photo, and a list builds only what is on screen: scroll to them
    final page = find.byType(Scrollable).first;
    await tester.scrollUntilVisible(
        find.byWidgetPredicate((w) =>
            w.key == const Key('gate-rejected') ||
            w.key == const Key('ood-rejected') ||
            (w is Text && (w.data ?? '').startsWith('Highest score'))),
        250,
        scrollable: page);
    // the picture with the spot passes the lesion gate, so it is classified
    expect(find.byKey(const Key('gate-rejected')), findsNothing, reason: 'gate bundled: $gated');
    // without a gate, the energy check may call the drawing "not a skin lesion photo"; then ask for the output anyway
    final anyway = find.text('Show the model output anyway');
    if (find.byKey(const Key('ood-rejected')).evaluate().isNotEmpty) {
      await tester.scrollUntilVisible(anyway, 250, scrollable: page);
      await tester.tap(anyway);
      await tester.pump(const Duration(milliseconds: 500));
    }
    await tester.scrollUntilVisible(find.textContaining('Highest score'), 250, scrollable: page);
    for (final code in ['AK', 'BCC', 'MEL', 'NV', 'SCC', 'BKL']) {
      expect(find.byKey(Key('score-$code'), skipOffstage: false), findsOneWidget, reason: code);
    }
    await tester.scrollUntilVisible(find.textContaining('model ran in'), 250, scrollable: page);
  });

  testWidgets('with a lesion gate, plain skin is not classified', (tester) async {
    final home = GlobalKey<HomePageState>();
    await tester.pumpWidget(SkinLesionApp(homeKey: home));
    await _waitFor(tester, find.textContaining('Self-check'));
    if (!_hasGate()) {
      // ignore: avoid_print
      print('this build has no lesion gate: nothing to check');
      return;
    }
    await tester.runAsync(() => home.currentState!.analyzeBytes(_photo(spot: false)));
    await tester.pump(const Duration(seconds: 1));
    await tester.scrollUntilVisible(find.byKey(const Key('gate-rejected')), 250,
        scrollable: find.byType(Scrollable).first);
    expect(find.textContaining('Highest score', skipOffstage: false), findsNothing);
    expect(find.byKey(const Key('score-MEL'), skipOffstage: false), findsNothing);
  });

  testWidgets('the classifier accepts only inputs of the expected size', (tester) async {
    await tester.runAsync(() async {
      final model = await SkinClassifier.load();
      expect(() => model.predict(Uint8List(10)), throwsArgumentError);
      final check = await model.selfCheck();
      // ignore: avoid_print
      print('self-check: ${check.passed} (${check.detail})');
      expect(check.passed, isTrue);
      await model.close();
    });
  });
}
