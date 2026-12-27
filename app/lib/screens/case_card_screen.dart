import 'package:flutter/material.dart';
import '../l10n/strings.dart';
import '../services/api_service.dart';

class CaseCardScreen extends StatefulWidget {
  const CaseCardScreen({super.key, required this.lang, required this.api});
  final String lang; final ApiService api;
  @override State<CaseCardScreen> createState() => _CaseCardScreenState();
}
class _CaseCardScreenState extends State<CaseCardScreen> {
  String msg = '';
  @override
  Widget build(BuildContext context) {
    return Padding(padding: const EdgeInsets.all(16), child: Column(crossAxisAlignment: CrossAxisAlignment.start, children:[
      Text(L10n.s(widget.lang,'case_card'), style: Theme.of(context).textTheme.headlineSmall),
      const SizedBox(height:8),
      const Text('1-tap shareable Case Card for KVK/agronomist (image + diagnosis + treatment + timeline).'),
      const SizedBox(height:12),
      FilledButton(onPressed: ()=>setState(()=>msg='Case card will be generated from diagnosis via /casecard API.'), child: Text(L10n.s(widget.lang,'share'))),
      const SizedBox(height:8), Text(msg),
      const SizedBox(height:12),
      Text(L10n.s(widget.lang,'disclaimer'), style: const TextStyle(color: Colors.brown)),
    ]));
  }
}