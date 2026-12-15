# FSL source distribution and licence

The [source archive](original-sources.tar.xz) contains unmodified FSL snapshots consulted while
implementing the PyTorch FLIRT, MCFLIRT, FNIRT, TOPUP, EDDY, DTIFIT, `applywarp`, BET,
BEDPOSTX, ProbtrackX and FAST4 paths. The snapshots are retained for licence compliance and
reproducible source provenance. The archive and [manifest](manifest.json) accompany releases as licence materials
outside the Python package. FNIT never loads or builds these files. Run
`tar -tJf original-sources.tar.xz` in this directory to list the files.
A wheel installs the archive and manifest under `share/fnit/licenses/fsl/`.
The manifest records the SHA-256 digest of the archive and each of its members.

Rows marked `validation_target` in the manifest match the FSL 6.0.7.4
validation package manifest. Other rows, including MCFLIRT, are separately
pinned implementation reference snapshots:

| component | tag | commit |
| --- | --- | --- |
| FAST4 | `2111.3` | `95ed4235b0647c08a9f2ad98155409ef4d9e122f` |
| FLIRT | `2111.2` | `5036b4620ea97db0050f2dc132fbb331dbba060c` |
| MCFLIRT | `2111.0` | `fa24cb88fba970fb9adc959713fee57bf3706d3e` |
| FNIRT | `2203.0` | `27f514a182b5972094e30d8ea79f4fad89cbf03d` |
| TOPUP | `2203.2` | `3e2cb9104e834ce18c10e4b7edddbd500d0c459c` |
| basisfield | `2203.1` | `9588bbe8eb8aa0939ddefd00df756aeb80d2305b` |
| miscmaths | `2203.2` | `7824d74cdfa9fb65de178f642c3c05e57c8c8868` |
| newimage | `2203.11` | `19e3ddd10138d8ea1394fd522fb0770435c61ddd` |
| warpfns | `2203.0` | `50ea45cb0b9661adba7844444cb38649ae44892b` |
| fugue | `2201.3` | `9d815181a19c4fe1aebac74e9fa6601cde4e1ded` |
| EDDY | `2111.0` | `ecfef26151c2613d0f4e1b45dcbbe100b58db50c` |
| fdt (DTIFIT) | `2202.6` | `f0287f09f09dc34e24b95c471127239be69b4022` |
| fdt (BEDPOSTX) | `2604.0` | `03e2b6bd88423e77386356a4c75b14cca5d90c6c` |
| ptx2 (ProbtrackX) | `2608.0` | `900e72c451c556d24d2629f9c2ffff12b2ee7bfc` |
| bet2 (BET) | `2111.9` | `d6b02000500516ce7d1c0c9fa23259ca7a83f7e3` |
| meshclass (BET) | `2111.0` | `228ca8e73b86b4466e4323be10da36bd5bfdfb07` |
| avwutils (BET) | `2209.8` | `fcc335218284a2b04d5d7eb17dd4cfba264d0295` |

[`manifest.json`](manifest.json) records the upstream repository, tag, commit,
Git tree, deterministic `git archive` SHA-256, and SHA-256 of every distributed
source file. The FSL 6.0.7.4 baseline applies only to rows marked
`validation_target`. All fdt and ptx2 source files are byte-identical to
their commits. Three ptx2 NIfTI test-data LFS pointers and four avwutils
NIfTI test fixtures are omitted because binary MRI files are not distributed
inside the Python package; their paths are recorded in `manifest.json`. The
original repositories are:

- <https://git.fmrib.ox.ac.uk/fsl/flirt.git>
- <https://git.fmrib.ox.ac.uk/fsl/mcflirt.git>
- <https://git.fmrib.ox.ac.uk/fsl/fnirt.git>
- <https://git.fmrib.ox.ac.uk/fsl/topup.git>
- <https://git.fmrib.ox.ac.uk/fsl/basisfield.git>
- <https://git.fmrib.ox.ac.uk/fsl/miscmaths.git>
- <https://git.fmrib.ox.ac.uk/fsl/newimage.git>
- <https://git.fmrib.ox.ac.uk/fsl/warpfns.git>
- <https://git.fmrib.ox.ac.uk/fsl/fugue.git>
- <https://git.fmrib.ox.ac.uk/fsl/eddy.git>
- <https://git.fmrib.ox.ac.uk/fsl/fdt.git>
- <https://git.fmrib.ox.ac.uk/fsl/ptx2.git>
- <https://git.fmrib.ox.ac.uk/fsl/bet2.git>
- <https://git.fmrib.ox.ac.uk/fsl/meshclass.git>
- <https://git.fmrib.ox.ac.uk/fsl/avwutils.git>

These sources and the modified Python ports are distributed under the
[FSL Software Licence, Release 6.0](../FSL-6.0.txt). The licence
permits redistribution without financial return when its conditions are passed
to recipients and all original and amended source code is included. It does
not permit commercial use. This project is not an official FSL release.

`sources/mcflirt-2111.0/` is the complete six-file MCFLIRT component from its
official tag. It accompanies the modified, source-derived Python implementation
in `fnit/mcflirt/` under the original-and-amended-source transmission condition.
The snapshot is byte-identical to the upstream commit; the original Makefile is
retained as source provenance and is not run by FNIT. This adds no executable,
image data, weight or unrelated FSL component. Shared NEWIMAGE and MISCMATHS
reference trees are already listed above. The manifest gives the precise
unprefixed `git archive --format=tar` hash and every source-file hash.
