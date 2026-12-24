# Brain replay pack compatibility

Before the menu update, the brain page showed a startup refusal in place of its controls when any configured pack failed. With dmipy-replay 0.2.0, an offline reproduction produced these messages:

| Choice | Message |
| --- | --- |
| CACTUS single bundle, 1 s | `it is not in its dataset on the Hub` |
| Canonical cylinder, 2 µm, 100 ms | `this page cannot read its window record: hf://SubstrateCommons/canonical-pores/packs/cylinder/d02.00um.rpk: no declared segment table (walk_params.segments, RPK.md 4.3) in its record` |
| Grey-matter spheres, 250 ms | ``the reader refuses it: hf://SubstrateCommons/grey-matter-spheres/packs/packed_spheres_leaky_250ms_c2_seg125ms.rpk: This pack carries `walk_params.n_t`, which this revision does not read; re-walk the pack with a conformant producer. A pack is never converted.`` |
| Grey-matter spheres, 100 ms | ``the reader refuses it: hf://SubstrateCommons/grey-matter-spheres/packs/gm_spheres_100ms.rpk: This pack carries `walk_params.n_t`, which this revision does not read; re-walk the pack with a conformant producer. A pack is never converted.`` |

The reproduction supplied the canonical cylinder's local bytes and a manifest without the retired segment record. It simulated the missing file's HTTP 404 and used minimal headers containing the legacy key for the two sphere files. The original headers could add further details to the reader's error.
