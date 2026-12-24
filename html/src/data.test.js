import { expect, test } from 'bun:test'
import { correct } from '@dipy/sucor'
import { inputs, readSeries, jobFor } from './data'

test('single DWI with and without a reverse b0', async () => {
  const files = ['AP', 'PA'].flatMap(side => ['nii.gz', 'json', 'bval', 'bvec'].map(ext => {
    const file = new File([Bun.file(`../benchmark/data/quick/DWI_dir80_${side}.${ext}`)], 'dwi.' + ext)
    return Object.assign(file, { webkitRelativePath: side + '/' + file.name })
  }))
  const [ap, pa] = await inputs(files)
  expect([ap.label, pa.label]).toEqual(['AP/dwi', 'PA/dwi'])
  await expect(readSeries({ ...pa, json: { ...pa.json, TotalReadoutTime: 0 } })).rejects.toThrow('TotalReadoutTime')
  const a = await readSeries(ap)
  const b = await readSeries({ ...pa, firstB0: true })
  expect([a.pe, b.pe]).toEqual(['j-', 'j'])
  expect(a.readout).toBe(0.0475693)
  expect(() => jobFor([a, a])).toThrow('opposite')

  // Native SuCor at (36, 36, 19) in the first volume, to one intensity unit.
  const center = (19 * 72 + 36) * 72 + 36
  const single = await correct(jobFor([a]))
  expect(single.affines).toHaveLength(21 * 16)
  expect(Math.round(single.plus[center])).toBe(294)
  const reverse = await correct(jobFor([a, b]))
  expect(Math.round(reverse.plus[center])).toBe(245)
  expect(reverse.minus).toBeUndefined()
}, 30000)
