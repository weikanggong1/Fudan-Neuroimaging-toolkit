"""Exercise the layout boundary without invoking any preprocessing commands."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

from fnit.head_orig import _layout as layout


class Layout(unittest.TestCase):
    def setUp(self):
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name)
        self.src = self.root/'archive/sub-Sample/ses-Visit'
        self.src.mkdir(parents=True)
        self.dst = self.root/'head/sub-Sample-FNIT_Head_orig/ses-Visit'
        self.ext = self.root/'extension/sub-Sample/ses-Visit'
        self.table = 'sub-Sample_ses-Visit_desc-UKB_idp.csv'

    def fixture(self):
        folder = self.src/'idp'
        rows = [layout.HEADER]
        audit, networks = {}, {}
        for i in range(2299):
            k = str(i+1)
            rows.append([k, 'Measure '+k, '0.1234567890123456' if i else 'nan'])
            audit[k] = dict(group='T1w', available=bool(i), method_or_reason='example')
        for j in range(12):
            k = str(j+10000)
            networks[k] = {'path': None}
            for i in range(549 + int(j<3)):
                rows.append([k, 'Component amplitudes, dimension 600 '
                             f'[volume, node {i+1}, IC{i+1}, amplitude]', 'nan'])
        layout.table(folder/self.table,rows)
        layout.write(folder/'audit.json',audit)
        layout.write(folder/'networks.json',networks)
        h = layout.sha(folder/self.table)
        layout.write(folder/'coverage.json',dict(subject=self.src.parent.name,session=self.src.name,
            table=self.table,sha256=h,schema=8890,missing=6592,available=2298,fields_sha256='fixture'))
        layout.write(self.src/'mni/finalized.json',dict(mni_outside=[],stages=[],idp=dict(sha256=h)))

    def test_paths(self):
        for folder in ('anat','func','dwi','perf','mni','gre','surface','noddi','fs_extra','subjects'):
            self.assertIsNone(layout.native_route(folder,'x','run',False))
        for key, group, suffix in [
            ('MRATOF','mra','angio'),
            ('MRASupport','mra','desc-coverage_mask'),
            ('MRAVesselMask','mra','desc-vessels_mask'),
            ('MRAVesselScore','mra','desc-vesselness_map'),
            ('autoPtxARL','tracts','tract-arl_probmap'),
            ('noddiOD','dwi','model-NODDI_ODmap'),
            ('tbssSkeletonFA','tbss','desc-skeleton_FAmap'),
            ('AROMA','func','task-rest_desc-AROMA_bold'),
        ]:
            self.assertEqual(layout.label_for(key,{}),(group,suffix,suffix))
        self.assertNotEqual(layout.label_for('dwiAD',{}),layout.label_for('dwiL1',{}))
        self.assertRaises(ValueError,layout.label_for,'Unknown',{})
        self.assertRaises(ValueError,layout.label_for,'ASLDeltaM01',{})
        single={'labels_by_delay':[dict(label='ASLDeltaM01',pld_s=1.8)]}
        self.assertEqual(layout.label_for('ASLDeltaM01',single)[1],'meanDeltaM')
        single['labels_by_delay'].append(dict(label='ASLDeltaM02',pld_s=2.2))
        self.assertEqual(layout.label_for('ASLDeltaM02',single)[1],'deltaMPLD2200ms')
        self.assertEqual(layout.native_route('mni/work/surface/rest.91k.dtseries.nii','x','',False),
                         'mni/func/surface/rest.91k.dtseries.nii')
        self.assertIsNone(layout.native_route('mni/work/tbss/FA_MNI.nii.gz','x','',False))

    def test_independent_copy(self):
        src = self.src/'source'
        dst = self.root/'new/output'
        src.write_bytes(b'original')
        layout.copy_independent(src,dst)
        self.assertFalse(src.samefile(dst))
        dst.write_bytes(b'changed')
        self.assertEqual(src.read_bytes(),b'original')
        self.assertRaises(ValueError,layout.copy_independent,src,dst)
        self.assertRaises(ValueError,layout.copy_independent,src,self.root/'bad','wrong hash')
        self.assertRaises(ValueError,layout.safe,self.root,'../escape')
        self.assertRaises(ValueError,layout.safe,self.root,str(src.resolve()))

    def test_missing_and_verified(self):
        self.fixture()
        layout.write(self.ext/'logs/mra.missing.json',dict(status='missing'))
        summary=layout.convert(self.src,mra=self.ext)
        self.assertEqual(summary['available'],2298)
        self.assertEqual(layout.verify(self.dst),summary)
        self.assertFalse((self.dst/'mra').exists())
        self.assertFalse((self.dst/'.fnit_release').exists())
        self.assertIn('mra',layout.read(self.dst/'validation/skipped.json'))
        with (self.dst/'idp/missing.csv').open(encoding='utf-8-sig') as f:
            self.assertEqual(len(list(csv.DictReader(f))),6592)
        file=self.dst/'idp'/self.table
        self.assertEqual(file.read_text(encoding='utf-8-sig'),
                         (self.src/'idp'/self.table).read_text(encoding='utf-8-sig'))
        self.assertRaises(ValueError,layout.convert,self.src)
        file.write_bytes(b'incomplete')
        self.assertRaises(ValueError,layout.verify,self.dst)

    def test_rejects_stale_or_foreign_visit(self):
        self.fixture()
        other=self.root/'foreign/sub-Another/ses-Visit'
        other.mkdir(parents=True)
        self.assertRaises(ValueError,layout.convert,self.src,mra=other)
        self.assertRaises(ValueError,layout.convert,self.src,destination=self.src)
        self.assertRaises(ValueError,layout.convert,self.src,destination=self.src/'sub-Sample-FNIT_Head_orig/ses-Visit')
        self.assertRaises(ValueError,layout.convert,self.src,peer=other)
        self.assertFalse(self.dst.exists())
        (self.src/'idp'/self.table).write_bytes(b'changed')
        self.assertRaises(ValueError,layout.convert,self.src)
        self.assertFalse(self.dst.exists())

    def test_scanner_maps_preserved(self):
        import numpy as np
        import nibabel as nb
        folder=self.ext/'mni/mra'
        folder.mkdir(parents=True)
        affine=np.array([[-1,0,0,90],[0,1,0,-126],[0,0,1,-72],[0,0,0,1]],float)
        image=np.zeros((182,218,182),dtype=np.uint8)
        image[1,2,3]=1
        prefix='sub-Sample_ses-Visit'
        items=[]
        for k in layout.MRA:
            f=folder/(prefix+'_'+k+'.nii.gz')
            nb.save(nb.Nifti1Image(image,affine),f)
            layout.write(f.with_name(f.name[:-7]+'.json'),dict(nonzero=1,Source='mra/angio.nii.gz',Interpolation='nn'))
            items.append(dict(label=k,relative_path='mra/'+f.name,resolution_mm=1,shape='182x218x182',sha256=layout.sha(f)))
        layout.write(folder/'manifest.json',dict(files=items,qc={}))
        index=layout.voxel_maps(self.src,self.dst,prefix,self.ext)
        self.assertEqual({r['label'] for r in index},set(layout.MRA.values()))
        self.assertEqual({r['sha256'] for r in index},{r['sha256'] for r in items})
        self.assertTrue(all(r['file'].startswith('mni/mra/') for r in index))
        (folder/'manifest.json').write_text(json.dumps(dict(files=items[:-1],qc={})))
        self.assertRaises(ValueError,layout.voxel_maps,self.src,self.root/'another',prefix,self.ext)


if __name__=='__main__':
    unittest.main()
