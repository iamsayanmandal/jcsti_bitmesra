#ifndef RANCHI_ZONES_H
#define RANCHI_ZONES_H

struct ZoneEntry {
  const char* name;
  double lat;
  double lng;
  float radius_m;
  const char* description;
};

const int RANCHI_ZONE_COUNT = 38;
const ZoneEntry RANCHI_ZONES[38] = {
  {"Police", 23.315924, 85.298197, 250.0f, "police station nearby, active patrol, cctv surveillance, bright street lights, safe area"},
  {"New Police Line", 23.388017, 85.310870, 250.0f, "police station nearby, active patrol, cctv surveillance, bright street lights, safe area"},
  {"New Police Line Quater", 23.385662, 85.311654, 250.0f, "police station nearby, active patrol, cctv surveillance, bright street lights, safe area"},
  {"HOSPITAL", 23.358734, 85.303009, 250.0f, "hospital medical center, security staff, emergency help nearby, well lit, busy road"},
  {"Rajendra Institute Of Medical Sciences Hospit", 23.390236, 85.350774, 250.0f, "hospital medical center, security staff, emergency help nearby, well lit, busy road"},
  {"Hospital Campus", 23.352538, 85.366908, 250.0f, "hospital medical center, security staff, emergency help nearby, well lit, busy road"},
  {"Ranchi Veterinary College", 23.439179, 85.339445, 350.0f, "educational campus, security guards, cctv cameras, crowded daytime, safe zone"},
  {"ranchi womens college", 23.379561, 85.329752, 350.0f, "educational campus, security guards, cctv cameras, crowded daytime, safe zone"},
  {"Birla Institute of Technology", 23.417569, 85.439409, 350.0f, "educational campus, security guards, cctv cameras, crowded daytime, safe zone"},
  {"BIT Mesra", 23.428758, 85.423614, 350.0f, "educational campus, security guards, cctv cameras, crowded daytime, safe zone"},
  {"Bhagawan Birsa Biological Park Zoo", 23.458277, 85.456384, 250.0f, "public park area, crowded morning and evening, quiet and dark after nightfall"},
  {"Sidhu Kanhu Park", 23.388122, 85.317704, 250.0f, "public park area, crowded morning and evening, quiet and dark after nightfall"},
  {"war memorial park", 23.397056, 85.387210, 250.0f, "public park area, crowded morning and evening, quiet and dark after nightfall"},
  {"Public Park", 23.377045, 85.329194, 250.0f, "public park area, crowded morning and evening, quiet and dark after nightfall"},
  {"Patel Park", 23.355345, 85.306190, 250.0f, "public park area, crowded morning and evening, quiet and dark after nightfall"},
  {"BIT Park", 23.415002, 85.442667, 250.0f, "public park area, crowded morning and evening, quiet and dark after nightfall"},
  {"krishna park", 23.336741, 85.319290, 250.0f, "public park area, crowded morning and evening, quiet and dark after nightfall"},
  {"NIGAM PARK", 23.360089, 85.309982, 250.0f, "public park area, crowded morning and evening, quiet and dark after nightfall"},
  {"Children's Park", 23.355535, 85.314137, 250.0f, "public park area, crowded morning and evening, quiet and dark after nightfall"},
  {"ashok nagar park", 23.348949, 85.305208, 250.0f, "public park area, crowded morning and evening, quiet and dark after nightfall"},
  {"Mecon Colony Park", 23.337318, 85.310212, 250.0f, "public park area, crowded morning and evening, quiet and dark after nightfall"},
  {"Nehru Park", 23.292631, 85.290457, 250.0f, "public park area, crowded morning and evening, quiet and dark after nightfall"},
  {"Ranchi Ring Road", 23.408320, 85.255231, 400.0f, "high speed highway stretch, heavy vehicles, poor lighting, isolated roadside, unsafe for walking"},
  {"Ranchi Ring Road", 23.444470, 85.416538, 400.0f, "high speed highway stretch, heavy vehicles, poor lighting, isolated roadside, unsafe for walking"},
  {"Ranchi Ring Road", 23.446238, 85.430042, 400.0f, "high speed highway stretch, heavy vehicles, poor lighting, isolated roadside, unsafe for walking"},
  {"Ranchi Ring Road", 23.413637, 85.263767, 400.0f, "high speed highway stretch, heavy vehicles, poor lighting, isolated roadside, unsafe for walking"},
  {"Ranchi Ring Road", 23.455611, 85.298867, 400.0f, "high speed highway stretch, heavy vehicles, poor lighting, isolated roadside, unsafe for walking"},
  {"Kanke Dam", 23.397384, 85.302883, 400.0f, "isolated lakeside or dam road, dark at night, no street lights, very few people"},
  {"Kanke Dam", 23.405078, 85.305015, 400.0f, "isolated lakeside or dam road, dark at night, no street lights, very few people, far from police help, unsafe stretch"},
  {"Dhurwa Dam", 23.284917, 85.258486, 400.0f, "isolated lakeside or dam road, dark at night, no street lights, very few people, far from police help, unsafe stretch"},
  {"Hatia Dam", 23.288055, 85.250126, 400.0f, "isolated lakeside or dam road, dark at night, no street lights, very few people, far from police help, unsafe stretch"},
  {"Tupudānā", 23.267231, 85.308194, 400.0f, "high speed highway stretch, heavy vehicles, poor lighting, isolated roadside, unsafe for walking"},
  {"Namkum", 23.279098, 85.394630, 300.0f, "residential or suburban neighborhood, moderate traffic, quiet streets at night, limited shops"},
  {"Namkum", 23.354667, 85.381494, 300.0f, "residential or suburban neighborhood, moderate traffic, quiet streets at night, limited shops"},
  {"Nāmkom", 23.340138, 85.364706, 300.0f, "residential or suburban neighborhood, moderate traffic, quiet streets at night, limited shops"},
  {"बूटी मोड़", 23.395423, 85.384365, 300.0f, "residential or suburban neighborhood, moderate traffic, quiet streets at night, limited shops"},
  {"Lalpur Chowk", 23.372151, 85.338293, 300.0f, "busy commercial market, crowded public place, shops open, street lights, cctv nearby"},
  {"Albert Ekka Chowk", 23.370197, 85.324903, 300.0f, "busy commercial market, crowded public place, shops open, street lights, cctv nearby"},
};

#endif // RANCHI_ZONES_H
