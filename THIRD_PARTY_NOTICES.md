# Third-party notices

`catretriever/adsorption_sites.py` is adapted from SurfGraph by Tristan Maxson and Siddharth Deshpande, including the local-environment modifications in the supplied CatRetriever research code. It is distributed under the GNU Lesser General Public License, version 2.1 or later. The license text is included in [licenses/LGPL-2.1.txt](licenses/LGPL-2.1.txt).

Changes made on November 30, 2026: consolidated the graph utilities, retained the local two-hop periodic graph and index-aware matching, removed unused visualization and hydrogen-bond routines, and identified adsorbates by ASE tag 2. The code remains available in Python source form for modification and replacement.

- Source: https://gitlab.com/jgreeley-group/graph-theory-surfaces
- Package metadata: https://pypi.org/project/surfgraph/
- Paper: Deshpande, Maxson, and Greeley (2020), https://doi.org/10.1038/s41524-020-0345-2

FAIRChem/UMA and MatterGen are external dependencies. Their source code and model weights are not included here. Follow their respective terms and model-access instructions:

- https://github.com/facebookresearch/fairchem
- https://huggingface.co/facebook/UMA
- https://github.com/microsoft/mattergen

This notice specifies the license of the adapted graph module; it does not assign a new project-wide license to the remaining CatRetriever code or checkpoint.
