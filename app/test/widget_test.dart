import 'package:flutter_test/flutter_test.dart';
import 'package:agri_cure_app/main.dart';

void main() {
  testWidgets('App loads home', (WidgetTester tester) async {
    await tester.pumpWidget(const AgriCureApp());
    expect(find.text('Agri-Cure'), findsOneWidget);
  });
}