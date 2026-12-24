import { copyFileSync, mkdirSync, readFileSync } from 'node:fs'
import { defineConfig } from 'vite'

// Bundling would merge the identical AP and PA gradient files.
const publicDir = '../build/demo-public'
mkdirSync(`${publicDir}/samples`, { recursive: true })
for (const side of ['AP', 'PA']) {
  for (const ext of ['nii.gz', 'json', 'bval', 'bvec']) {
    const name = `DWI_dir80_${side}.${ext}`
    copyFileSync('../benchmark/data/quick/' + name, `${publicDir}/samples/${name}`)
  }
}

export default defineConfig({
  base: './',
  publicDir,
  server: { port: 8092 },
  worker: { format: 'es' },
  build: { target: 'esnext', license: { fileName: 'licenses.md' } },
  optimizeDeps: { exclude: ['@niivue/dcm2niix', '@dipy/sucor'] },
  plugins: [{
    name: 'toolbar-icons',
    generateBundle() {
      const notices = ['@dipy/sucor/LICENSE', '@dipy/sucor/NOTICE.md', '@niivue/dcm2niix/NOTICES', '@tabler/icons/LICENSE']
      const source = notices.map(path => '# ' + path + '\n\n' + readFileSync('node_modules/' + path, 'utf8')).join('\n\n')
        + '\n\n# DiffusionBench quick\n\n' + readFileSync('../benchmark/data/LICENSE', 'utf8')
      this.emitFile({ type: 'asset', fileName: 'notices.md', source })
    },
    transformIndexHtml(html) {
      return html.replace(/<i data-icon="([\w-]+)"><\/i>/g, (_, name) =>
        readFileSync(`node_modules/@tabler/icons/icons/outline/${name}.svg`, 'utf8')
          .replace('<svg', '<svg aria-hidden="true"'))
    }
  }]
})
