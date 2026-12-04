/// Runs on an Android device or emulator with the model that is bundled in assets/model/:
///   `flutter test integration_test -d <device-id>`
library;

import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:integration_test/integration_test.dart';
import 'package:skin_lesion_app/main.dart';
import 'package:skin_lesion_app/src/classifier.dart';
import 'package:skin_lesion_app/src/home_page.dart';

Uint8List _photo() {
  final image = img.Image(width: 1200, height: 900);
  img.fill(image, color: img.ColorRgb8(205, 155, 135));
  img.fillCircle(image, x: 620, y: 430, radius: 160, color: img.ColorRgb8(105, 65, 50));
  return img.encodeJpg(image, quality: 92);
}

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

    // analyzeBytes completes after the result (or an error) is in the state
    await tester.runAsync(() => home.currentState!.analyzeBytes(_photo()));
    await tester.pump(const Duration(seconds: 1));
    expect(find.textContaining('could not'), findsNothing);

    // on a phone screen the results are below the photo, and a list builds only what is on screen: scroll to them
    final page = find.byType(Scrollable).first;
    // the drawn test picture may be rejected as "not a skin lesion photo"; then ask for the output anyway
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
