# Brain replay pack compatibility

Before the menu update, the brain page showed a startup refusal in place of its controls when any configured pack failed. With dmipy-replay 0.2.0, an offline reproduction produced these messages:

| Choice | Message |
| --- | --- |
| CACTUS single bundle, 1 s | `it is not in its dataset on the Hub` |
| Canonical cylinder, 2 µm, 100 ms | `this page cannot read its window record: hf://SubstrateCommons/canonical-pores/packs/cylinder/d02.00um.rpk: no declared segment table (walk_params.segments, RPK.md 4.3) in its record` |
| Grey-matter spheres, 250 ms | ``the reader refuses it: hf://SubstrateCommons/grey-matter-spheres/packs/packed_spheres_leaky_250ms_c2_seg125ms.rpk: This pack carries `walk_params.n_t`, which this revision does not read; re-walk the pack with a conformant producer. A pack is never converted.`` |
| Grey-matter spheres, 100 ms | ``the reader refuses it: hf://SubstrateCommons/grey-matter-spheres/packs/gm_spheres_100ms.rpk: This pack carries `walk_params.n_t`, which this revision does not read; re-walk the pack with a conformant producer. A pack is never converted.`` |

The reproduction supplied the canonical cylinder's local bytes and a manifest without the retired segment record. It simulated the missing file's HTTP 404 and used minimal headers containing the legacy key for the two sphere files. The original headers could add further details to the reader's error.

## The 100 ms choices

The brain needs an isotropically averaged pose response for the compartment assigned to grey matter. The sphere's pools take the page's grey-matter T1 and T2. The geometry is that of an isolated, impermeable sphere. All three candidates are 100 ms walks for the same gradient envelope. At the page's highest prefilled b-value (6,000 s/mm²) and longest timing that fits those walks (TE 100 ms), the 6.0, 10.1 and 15.0 µm spheres gave bare signals of 0.982, 0.873 and 0.564 relative to b = 0. The b-value field also accepts custom values.

The 10.1 µm sphere has the lowest PGSE error and Monte-Carlo floor in the three packs' certificates (0.000215 and 0.00464 in signal units). Its attenuation is 0.127 at the tested upper timing and prefilled b-value. The 1 s white-matter and 250 ms grey-matter walks are unavailable. The 160 ms long-TE and 184 ms stimulated-echo classes exceed the canonical walks.
