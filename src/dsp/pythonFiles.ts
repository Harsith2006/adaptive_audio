export interface PythonFileEntry {
  path: string; // e.g., adaptive_audio_engine/dsp/biquad.py
  relativePath: string; // e.g., dsp/biquad.py
  content: string;
  category: 'Core' | 'DSP' | 'AI' | 'UI' | 'Docs';
}

const rawModules = import.meta.glob('/adaptive_audio_engine/**/*', {
  query: '?raw',
  import: 'default',
  eager: true,
}) as Record<string, string>;

function categorize(rel: string): PythonFileEntry['category'] {
  if (rel.startsWith('dsp/')) return 'DSP';
  if (rel.startsWith('ai/')) return 'AI';
  if (rel.startsWith('ui/')) return 'UI';
  if (rel.endsWith('.md') || rel.endsWith('.txt')) return 'Docs';
  return 'Core';
}

export const PYTHON_PROJECT_FILES: PythonFileEntry[] = Object.entries(rawModules)
  .map(([fullPath, content]) => {
    const cleanPath = fullPath.replace(/^\/+/, '');
    const relativePath = cleanPath.replace(/^adaptive_audio_engine\//, '');
    return {
      path: cleanPath,
      relativePath,
      content,
      category: categorize(relativePath),
    };
  })
  .filter((f) => !f.relativePath.includes('__pycache__') && !f.relativePath.endsWith('.pyc'))
  .sort((a, b) => {
    const order: Record<PythonFileEntry['category'], number> = {
      Core: 0,
      DSP: 1,
      AI: 2,
      UI: 3,
      Docs: 4,
    };
    const diff = order[a.category] - order[b.category];
    return diff !== 0 ? diff : a.relativePath.localeCompare(b.relativePath);
  });
