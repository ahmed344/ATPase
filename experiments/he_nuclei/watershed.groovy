// Native calibrated QuPath watershed with the MyoPath H&E stain vectors.
import com.google.gson.Gson
import groovy.transform.CompileStatic
import java.awt.image.BufferedImage
import javax.imageio.ImageIO
import qupath.lib.color.ColorDeconvolutionStains
import qupath.lib.images.ImageData
import qupath.lib.images.servers.ImageServerMetadata
import qupath.lib.images.servers.WrappedBufferedImageServer
import qupath.lib.objects.PathObject
import qupath.lib.objects.PathObjects
import qupath.lib.regions.ImagePlane
import qupath.lib.roi.ROIs
import qupath.lib.scripting.QP

@CompileStatic
void saveNuclei(Collection<PathObject> objects, int w, int h, File output) {
    if (objects.size() > 65535) throw new IllegalStateException("Tile exceeds uint16 label capacity")
    def image = new BufferedImage(w, h, BufferedImage.TYPE_USHORT_GRAY)
    int label = 0
    for (def object : objects) {
        def roi = object instanceof qupath.lib.objects.PathCellObject ? object.getNucleusROI() : object.getROI()
        if (roi == null) throw new IllegalStateException("Missing nucleus ROI")
        def shape = roi.getShape()
        def box = shape.getBounds()
        label++
        for (int y = Math.max(0,(int)box.y); y < Math.min(h,box.y+box.height); y++) {
            for (int x = Math.max(0,(int)box.x); x < Math.min(w,box.x+box.width); x++) {
                if (shape.contains(x+0.5d,y+0.5d)) image.getRaster().setSample(x,y,0,label)
            }
        }
    }
    if (!ImageIO.write(image, "png", output)) throw new IOException("Cannot encode nuclear labels")
}
def job = new Gson().fromJson(new File(args[0]).text, Map.class)
def p = job.params
def stains = ColorDeconvolutionStains.parseColorDeconvolutionStainsArg(
    '{"Name":"H&E default","Stain 1":"Hematoxylin","Values 1":"0.6511078257574492 0.7011930431234068 0.29049426072255424","Stain 2":"Eosin","Values 2":"0.21589893562087106 0.8011960501132093 0.5580972485873467","Background":"255 255 255"}')
for (def tile : job.tiles) {
    def rgb = ImageIO.read(new File(tile.image))
    def server = new WrappedBufferedImageServer(tile.image, rgb)
    try {
        server.setMetadata(new ImageServerMetadata.Builder(server.getMetadata())
                .pixelSizeMicrons(tile.pitch[0] as double, tile.pitch[1] as double).build())
        def data = new ImageData(server, ImageData.ImageType.BRIGHTFIELD_H_E)
        data.setColorDeconvolutionStains(stains)
        def roi = ROIs.createRectangleROI(0,0,rgb.width,rgb.height,ImagePlane.getDefaultPlane())
        def parent = PathObjects.createAnnotationObject(roi)
        data.getHierarchy().addObject(parent)
        data.getHierarchy().getSelectionModel().setSelectedObject(parent)
        def values = [detectionImageBrightfield:'Hematoxylin OD',
                requestedPixelSizeMicrons:server.getPixelCalibration().getAveragedPixelSizeMicrons(),
                backgroundRadiusMicrons:p.background, medianRadiusMicrons:0, sigmaMicrons:p.sigma,
                minAreaMicrons:p.min_area, maxAreaMicrons:500, threshold:p.threshold, maxBackground:2,
                watershedPostProcess:true, cellExpansionMicrons:0, includeNuclei:true,
                smoothBoundaries:true, makeMeasurements:true]
        if (!QP.runPlugin('qupath.imagej.detect.cells.WatershedCellDetection',data,values))
            throw new IllegalStateException("QuPath watershed failed")
        saveNuclei(data.getHierarchy().getDetectionObjects(),rgb.width,rgb.height,new File(tile.output))
    } finally {
        server.close()
    }
}
