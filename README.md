# gocon360max2
Telemetry overlay for GoPro 360 Max2 video footage. 

![A screenshot of GoPro 360 Max2 video with telemetry overlay](screenshot.png)

Sample use:

    # pip install opencv-python
    python3 gauge_overlay.py GS010219_1796595645716.mp4 \
    --telemetry GS010219.LRV \
    -ss 14:14 \
    -to 16:22 \
    -o out.mp4 \
    -vf "scale=in_range=pc:out_range=pc,format=gbrp16le,lut3d=file=GoPro_MAX2_GP-Log_to_Rec.709_Natural_33.cube,scale=in_range=pc:out_range=tv,format=yuv420p,fps=30"
