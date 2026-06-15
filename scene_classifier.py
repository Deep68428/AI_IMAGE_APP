
from PIL import Image, ExifTags
import requests
import io

def convert_to_degrees(value):
    """Convert GPS coordinates to degrees."""
    try:
        d, m, s = value
        return float(d) + (float(m) / 60.0) + (float(s) / 3600.0)
    except Exception as e:
        print(f"Error converting GPS value to degrees: {e}")
        return None
 
def reverse_geocode(lat, lon):
    """Get location name from GPS coordinates using OpenStreetMap Nominatim."""
    try:
        url = "https://nominatim.openstreetmap.org/reverse"
        params = {
            "format": "json",
            "lat": lat,
            "lon": lon,
            "zoom": 18,
            "addressdetails": 1
        }
        headers = {
            "User-Agent": "ExifMetadataReader/1.0 (your_email@example.com)"
        }
        response = requests.get(url, params=params, headers=headers)
        data = response.json()
        return data.get("display_name", "Unknown location")
    except Exception as e:
        print(f"Reverse geocoding failed: {e}")
        return "Unknown location"
    
def extract_image_metadata(image_path):
    try:
        img = Image.open(image_path)
        exifdata = img._getexif()

        if not exifdata:
            return {"PlaceName": "No GPS found"}

        gps_data = {}
        for tag_id, value in exifdata.items():
            tag = ExifTags.TAGS.get(tag_id, tag_id)

            if tag == "GPSInfo":
                for t in value:
                    sub_tag = ExifTags.GPSTAGS.get(t, t)
                    gps_data[sub_tag] = value[t]

        if not gps_data:
            return {"PlaceName": "No GPS found"}

        # extract lat/lon
        lat = lon = None
        if "GPSLatitude" in gps_data and "GPSLatitudeRef" in gps_data:
            lat = convert_to_degrees(gps_data["GPSLatitude"])
            if gps_data["GPSLatitudeRef"] != "N":
                lat = -lat
        if "GPSLongitude" in gps_data and "GPSLongitudeRef" in gps_data:
            lon = convert_to_degrees(gps_data["GPSLongitude"])
            if gps_data["GPSLongitudeRef"] != "E":
                lon = -lon

        if lat and lon:
            return {
                "Latitude": lat,
                "Longitude": lon,
                "PlaceName": reverse_geocode(lat, lon)
            }
        else:
            return {"PlaceName": "No GPS found"}

    except Exception as e:
        return {"PlaceName": "No GPS found"}
