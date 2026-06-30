# SWaT raw dataset files

This folder contains the local SWaT dataset files used by the reproduction code.

Expected files:

- `SWaT_Dataset_Normal_v1.xlsx`: normal-operation data used by default.
- `SWaT_Dataset_Normal_v0.xlsx`: alternate normal-operation release.
- `SWaT_Dataset_Attack_v0.xlsx`: attack data.
- `List_of_attacks_Final.xlsx`: attack window metadata.
- `A Dataset to Support Research in the Design of Secure Water Treatment Systems.pdf`: dataset reference paper.
- `SWaT_a_water_treatment_testbed_for_research_and_training_on_ICS_security.pdf`: SWaT testbed reference.
- `swat数据集流程.png`: local process-flow note image.

The large binary files in this folder are tracked with Git LFS. On a fresh Linux
machine, install Git LFS before cloning or run:

```bash
git lfs install
git lfs pull
```
