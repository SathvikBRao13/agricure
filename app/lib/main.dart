import 'package:flutter/material.dart';
import 'l10n/strings.dart';
import 'services/api_service.dart';
import 'screens/scan_screen.dart';
import 'screens/timeline_screen.dart';
import 'screens/case_card_screen.dart';

void main() => runApp(const AgriCureApp());

class AgriCureApp extends StatefulWidget {
  const AgriCureApp({super.key});
  @override
  State<AgriCureApp> createState() => _AgriCureAppState();
}

class _AgriCureAppState extends State<AgriCureApp> {
  String lang = 'en';
  final api = ApiService();
  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Agri-Cure',
      theme: ThemeData(colorScheme: ColorScheme.fromSeed(seedColor: const Color(0xFF2E7D32)), useMaterial3: true),
      home: HomeScreen(lang: lang, api: api, onLang: (v) => setState(() => lang = v)),
    );
  }
}

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key, required this.lang, required this.api, required this.onLang});
  final String lang; final ApiService api; final ValueChanged<String> onLang;
  @override State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  int idx = 0;

  Future<void> _editServerUrl() async {
    final ctrl = TextEditingController(text: widget.api.baseUrl);
    final newUrl = await showDialog<String>(
      context: context,
      builder: (ctx) => AlertDialog(
        title: const Text('Backend Server URL'),
        content: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            TextField(
              controller: ctrl,
              decoration: const InputDecoration(labelText: 'Base URL', hintText: 'http://127.0.0.1:8000'),
            ),
            const SizedBox(height: 8),
            const Text(
              'Real phone + adb reverse: http://127.0.0.1:8000\n'
              'Real phone Wi-Fi: http://10.230.78.147:8000\n'
              'Android emulator: http://10.0.2.2:8000',
              style: TextStyle(fontSize: 12),
            ),
          ],
        ),
        actions: [
          TextButton(onPressed: () => Navigator.pop(ctx), child: const Text('Cancel')),
          FilledButton(onPressed: () => Navigator.pop(ctx, ctrl.text.trim()), child: const Text('Save')),
        ],
      ),
    );
    if (newUrl != null && newUrl.isNotEmpty) {
      setState(() => widget.api.baseUrl = newUrl);
      if (mounted) {
        ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('Server: ${widget.api.baseUrl}')));
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final pages = [
      ScanScreen(lang: widget.lang, api: widget.api),
      TimelineScreen(lang: widget.lang),
      CaseCardScreen(lang: widget.lang, api: widget.api),
    ];
    return Scaffold(
      appBar: AppBar(title: Text(L10n.s(widget.lang, 'app_title')), actions: [
        IconButton(
          tooltip: 'Server URL',
          icon: const Icon(Icons.settings_ethernet),
          onPressed: _editServerUrl,
        ),
        DropdownButton<String>(value: widget.lang, underline: const SizedBox(),
          items: L10n.supported.map((l) => DropdownMenuItem(value: l, child: Text(l.toUpperCase()))).toList(),
          onChanged: (v) { if (v != null) widget.onLang(v); })
      ]),
      body: Column(
        children: [
          Material(
            color: Theme.of(context).colorScheme.surfaceContainerHighest,
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 6),
              child: Row(children: [
                const Icon(Icons.cloud, size: 16),
                const SizedBox(width: 6),
                Expanded(child: Text('Server: ${widget.api.baseUrl}', style: const TextStyle(fontSize: 12), overflow: TextOverflow.ellipsis)),
                TextButton(onPressed: _editServerUrl, child: const Text('Change')),
              ]),
            ),
          ),
          Expanded(child: pages[idx]),
        ],
      ),
      bottomNavigationBar: NavigationBar(selectedIndex: idx, onDestinationSelected: (i)=>setState(()=>idx=i), destinations: [
        NavigationDestination(icon: const Icon(Icons.camera_alt), label: L10n.s(widget.lang,'scan')),
        NavigationDestination(icon: const Icon(Icons.timeline), label: L10n.s(widget.lang,'timeline')),
        NavigationDestination(icon: const Icon(Icons.share), label: L10n.s(widget.lang,'case_card')),
      ]),
    );
  }
}
