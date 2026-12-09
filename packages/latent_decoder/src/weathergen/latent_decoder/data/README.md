# Offline basemap

`land_50m.json` contains Natural Earth 1:50 million land polygons, version 5.1.2.
Coordinates are longitude/latitude in degrees, rounded to three decimal places.
The structure is a list of polygons, each containing its exterior ring followed
by any interior rings. All rings and antimeridian boundaries are retained.

Source: https://github.com/nvkelso/natural-earth-vector/blob/v5.1.2/geojson/ne_50m_land.geojson

Natural Earth data is public domain:
https://www.naturalearthdata.com/about/terms-of-use/

To regenerate, read the source GeoJSON, collect each Polygon's coordinates (or
each member of a MultiPolygon), round each coordinate to three decimal places,
and serialize the resulting list as compact JSON. No runtime downloads are needed.
