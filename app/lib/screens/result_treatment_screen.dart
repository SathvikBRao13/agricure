import 'package:flutter/material.dart';
import '../l10n/strings.dart';

/// Result + Treatment + Questions screen.
class ResultTreatmentScreen extends StatelessWidget {
  const ResultTreatmentScreen({super.key, required this.lang, required this.diagnosis, required this.treatment});
  final String lang;
  final Map<String, dynamic> diagnosis;
  final Map<String, dynamic> treatment;

  @override
  Widget build(BuildContext context) {
    String t(String k) => L10n.s(lang, k);
    final steps = (treatment['steps'] as List?) ?? const [];
    final conditionId = (diagnosis['condition_id'] ?? treatment['condition_id'] ?? '').toString();
    final isNonTarget = conditionId.startsWith('other:') || conditionId == 'non_target_tree';
    final isHealthy = conditionId.endsWith(':healthy') || conditionId == 'healthy';
    final modelMode = (diagnosis['model_mode'] ?? treatment['model_mode'] ?? 'unknown').toString();
    final conditionName = (diagnosis['condition_name'] ?? treatment['condition_name'] ?? 'Unknown').toString();
    final severity = (diagnosis['severity'] ?? 'unknown').toString();
    final area = diagnosis['affected_area_pct']?.toString() ?? '?';
    final disclaimer = (treatment['disclaimer'] ?? t('disclaimer')).toString();

    return Scaffold(
      appBar: AppBar(title: Text(t('result'))),
      body: ListView(padding: const EdgeInsets.all(16), children: [
        Text(conditionName, style: Theme.of(context).textTheme.headlineSmall),
        const SizedBox(height: 6),
        Wrap(spacing: 8, runSpacing: 8, children: [
          Chip(label: Text('mode: $modelMode')),
          Chip(label: Text('severity: $severity')),
          Chip(label: Text('area: $area%')),
          if (isNonTarget) const Chip(label: Text('non-target')),
          if (isHealthy) const Chip(label: Text('healthy')),
        ]),
        const SizedBox(height: 8),
        Text(disclaimer, style: const TextStyle(color: Colors.brown)),
        if (modelMode != 'trained-dl')
          const Padding(
            padding: EdgeInsets.only(top: 8),
            child: Text('Untrained/fallback mode: verify before action.', style: TextStyle(color: Colors.deepOrange, fontWeight: FontWeight.w600)),
          ),
        if (isNonTarget)
          const Padding(
            padding: EdgeInsets.only(top: 8),
            child: Text('Non-target plant/tree detected. No disease treatment recommended.', style: TextStyle(color: Colors.deepOrange, fontWeight: FontWeight.w700)),
          ),
        const Divider(),
        if (steps.isEmpty)
          const ListTile(
            leading: Icon(Icons.info_outline),
            title: Text('No verified treatment steps available.'),
            subtitle: Text('Consult local KVK/agronomist before any chemical use.'),
          ),
        ...steps.whereType<Map>().map((raw) {
          final s = raw.cast<String, dynamic>();
          final cat = (s['category'] ?? 'step').toString();
          final action = (s['action'] ?? '').toString();
          final dose = (s['dosage_note'] ?? 'N/A').toString();
          final safety = (s['safety_note'] ?? 'N/A').toString();
          final wait = s['waiting_period_days']?.toString() ?? '0';
          final source = (s['source'] ?? 'N/A').toString();
          final verify = s['verification_needed'] == true;
          return ListTile(
            title: Text('$cat: $action'),
            subtitle: Text('Dose: $dose\nSafety: $safety | Wait days: $wait\nSource: $source | verify_needed=$verify'),
          );
        }),
        if (treatment['escalation'] != null)
          ListTile(leading: const Icon(Icons.warning), title: Text('Escalation: ${treatment['escalation']}')),
      ]),
    );
  }
}