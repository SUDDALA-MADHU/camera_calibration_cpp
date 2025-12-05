Building the Program
1. Create Build Directory
mkdir build && cd build

2. Run CMake
cmake ..

3. Build
make

4. Run

Make sure image folder path in code is correct:

std::string path = "/path/to/calibration_images/*";


Run:

./calibration

#############################################
Ensure all calibration images are same resolution

Use 20–30 good-quality images for best results

Keep checkerboard flat and well-lit

Avoid motion blur and shadows

## Example Output #####
Total images found: 45
Images with valid corners: 38
After blur filtering: 32
After reprojection filtering: 28

Mean reprojection error: 0.41 px

### Final Results######

The script outputs the final camera matrix:

[ fx   0   cx ]
[ 0   fy   cy ]
[ 0    0    1 ]


And distortion coefficients:

[k1, k2, p1, p2, k3]
