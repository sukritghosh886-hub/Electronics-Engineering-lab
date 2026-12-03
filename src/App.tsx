import {useState} from 'react';
import {TopBar, ActiveTab} from './components/TopBar';
import {OverviewSection} from './components/OverviewSection';
import {SalienceExplorer} from './components/SalienceExplorer';
import {ResultsAndAblations} from './components/ResultsAndAblations';
import {FailureAnalysis} from './components/FailureAnalysis';
import {usePersistentLabState} from './hooks/usePersistentLabState';

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('overview');
  const labState = usePersistentLabState();

  return (
    <div className="min-h-screen flex flex-col bg-[#F8FAFC] text-slate-900">
      <TopBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
      />

      <main className="flex-1">
        {activeTab === 'overview' && <OverviewSection onNavigate={setActiveTab} />}
        {activeTab === 'explorer' && <SalienceExplorer labState={labState} />}
        {activeTab === 'results' && <ResultsAndAblations />}
        {activeTab === 'failures' && <FailureAnalysis />}
      </main>

      <footer className="border-t border-slate-200 bg-white mt-12">
        <div className="mx-auto max-w-[1440px] px-6 py-5 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2 text-xs text-slate-500">
          <span>Electronics Engineering Lab · Vision-Language Distillation Workbench</span>
          <span className="font-mono">
            Seed 42 · MMMU-Pro Standard & Vision-Only · Benchmark & Salience Suite
          </span>
        </div>
      </footer>
    </div>
  );
}
