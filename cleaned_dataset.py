"""

Dataset generation script for a real-estate value predictor.

Creates:
1. dataset/nearby_places.csv
2. dataset/Real_Estate_House_Data.csv

IMPORTANT: Property rates and generated prices are synthetic estimates for
software testing, not verified market transactions or valuation data.
Coordinates are supplied approximate points and should be verified before use.

"""



import os

import random

import pandas as pd

import numpy as np



BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")

os.makedirs(DATASET_DIR, exist_ok=True)



# -------------------------------------------------------------

# 1. GENERATE NEARBY PLACES (BENGALURU & KERALA)

# -------------------------------------------------------------

places_data = [

    # ==================== BENGALURU ====================

    # Railway Stations

    ("Krantivira Sangolli Rayanna (Bengaluru City) Railway Station", "Railway Station", 12.9781, 77.5695, "Bengaluru"),

    ("Yesvantpur Junction Railway Station", "Railway Station", 13.0234, 77.5503, "Bengaluru"),

    ("Bengaluru Cantt Railway Station", "Railway Station", 12.9937, 77.5982, "Bengaluru"),

    ("Krishnarajapuram (KR Puram) Railway Station", "Railway Station", 13.0016, 77.6775, "Bengaluru"),

    ("Baiyappanahalli Railway Station", "Railway Station", 12.9922, 77.6525, "Bengaluru"),

    ("Sir M. Visvesvaraya Terminal (SMVB) Baiyappanahalli", "Railway Station", 13.0039, 77.6536, "Bengaluru"),

    ("Kengeri Railway Station", "Railway Station", 12.9125, 77.4815, "Bengaluru"),

    ("Yelahanka Junction Railway Station", "Railway Station", 13.1007, 77.5963, "Bengaluru"),

    ("Whitefield Railway Station", "Railway Station", 12.9961, 77.7612, "Bengaluru"),

    ("Malleswaram Railway Station", "Railway Station", 13.0042, 77.5689, "Bengaluru"),

    ("Bengaluru East Railway Station", "Railway Station", 13.0015, 77.6185, "Bengaluru"),

    ("Banaswadi Railway Station", "Railway Station", 13.0143, 77.6510, "Bengaluru"),

    ("Hebbal Railway Station", "Railway Station", 13.0358, 77.5970, "Bengaluru"),

    ("Nayandahalli Railway Station", "Railway Station", 12.9415, 77.5250, "Bengaluru"),

    ("Chikkabanavara Junction Railway Station", "Railway Station", 13.0780, 77.5040, "Bengaluru"),

    ("Lottegollahalli Railway Station", "Railway Station", 13.0420, 77.5680, "Bengaluru"),

    ("Kodigehalli Railway Station", "Railway Station", 13.0620, 77.5870, "Bengaluru"),

    ("Jnanabharathi Railway Station", "Railway Station", 12.9390, 77.5050, "Bengaluru"),

    ("Karmelaram Railway Station", "Railway Station", 12.9090, 77.7010, "Bengaluru"),

    ("Belandur Road Railway Station", "Railway Station", 12.9290, 77.6780, "Bengaluru"),

    ("Hoodi Halt Railway Station", "Railway Station", 12.9910, 77.7150, "Bengaluru"),

    ("Soldevanahalli Railway Station", "Railway Station", 13.0730, 77.4860, "Bengaluru"),

    ("Nelamangala Railway Station", "Railway Station", 13.0990, 77.3930, "Bengaluru"),

    ("Channasandra Railway Station", "Railway Station", 13.0130, 77.6800, "Bengaluru"),

    ("Marathahalli Road Railway Station", "Railway Station", 12.9560, 77.7060, "Bengaluru"),





    # Metro Stations

    ("Nadaprabhu Kempegowda Station Majestic Metro", "Metro Station", 12.9757, 77.5728, "Bengaluru"),

    ("MG Road Metro Station", "Metro Station", 12.9756, 77.6066, "Bengaluru"),

    ("Indiranagar Metro Station", "Metro Station", 12.9784, 77.6386, "Bengaluru"),

    ("Baiyappanahalli Metro Station", "Metro Station", 12.9907, 77.6528, "Bengaluru"),

    ("Whitefield (Kadugodi) Metro Station", "Metro Station", 12.9965, 77.7610, "Bengaluru"),

    ("Hopefarm Channasandra Metro Station", "Metro Station", 12.9845, 77.7523, "Bengaluru"),

    ("Kundalahalli Metro Station", "Metro Station", 12.9675, 77.7126, "Bengaluru"),

    ("Electronic City Metro Station", "Metro Station", 12.8452, 77.6602, "Bengaluru"),

    ("Silk Board Metro Station", "Metro Station", 12.9172, 77.6228, "Bengaluru"),

    ("Jayanagar Metro Station", "Metro Station", 12.9298, 77.5801, "Bengaluru"),



    # Airports

    ("Kempegowda International Airport (BLR)", "Airport", 13.1986, 77.7066, "Bengaluru"),

    ("HAL Bangalore Airport", "Airport", 12.9500, 77.6682, "Bengaluru"),



    # Education

    ("Indian Institute of Science (IISc)", "Education", 13.0219, 77.5671, "Bengaluru"),

    ("Indian Institute of Management Bangalore (IIMB)", "Education", 12.8958, 77.6010, "Bengaluru"),

    ("RV College of Engineering (RVCE)", "Education", 12.9237, 77.4987, "Bengaluru"),

    ("PES University Ring Road Campus", "Education", 12.9344, 77.5345, "Bengaluru"),

    ("Delhi Public School Bangalore Whitefield", "Education", 12.9814, 77.7588, "Bengaluru"),



    # Healthcare

    ("Manipal Hospital Old Airport Road", "Healthcare", 12.9592, 77.6499, "Bengaluru"),

    ("Columbia Asia (Manipal) Hospital Whitefield", "Healthcare", 12.9701, 77.7498, "Bengaluru"),

    ("Apollo Hospitals Bannerghatta Road", "Healthcare", 12.8931, 77.5972, "Bengaluru"),

    ("Fortis Hospital Cunningham Road", "Healthcare", 12.9881, 77.5941, "Bengaluru"),

    ("Sakra World Hospital Marathahalli", "Healthcare", 12.9331, 77.6912, "Bengaluru"),



    # Transportation

    ("Kempegowda Bus Station (Majestic)", "Transportation", 12.9772, 77.5714, "Bengaluru"),

    ("Whitefield TTMC Bus Station", "Transportation", 12.9688, 77.7495, "Bengaluru"),

    ("Silk Board Junction Bus Interchange", "Transportation", 12.9175, 77.6231, "Bengaluru"),



    # Shopping

    ("Phoenix Marketcity Whitefield", "Shopping", 12.9961, 77.6974, "Bengaluru"),

    ("Nexus Mall (Forum) Koramangala", "Shopping", 12.9348, 77.6112, "Bengaluru"),

    ("Orion Mall Rajajinagar", "Shopping", 13.0112, 77.5551, "Bengaluru"),



    # Employment

    ("International Tech Park Bangalore (ITPB) Whitefield", "Employment", 12.9861, 77.7378, "Bengaluru"),

    ("Manyata Tech Park Hebbal", "Employment", 13.0494, 77.6202, "Bengaluru"),

    ("Electronics City Phase 1 Infosys Campus", "Employment", 12.8441, 77.6632, "Bengaluru"),

    ("Embassy TechVillage Outer Ring Road", "Employment", 12.9281, 77.6924, "Bengaluru"),



    # Recreation

    ("Lalbagh Botanical Garden", "Recreation", 12.9507, 77.5848, "Bengaluru"),

    ("Cubbon Park", "Recreation", 12.9763, 77.5929, "Bengaluru"),



    # Essential Services

    ("Bengaluru City Police Commissionerate", "Essential Services", 12.9818, 77.5982, "Bengaluru"),

    ("Whitefield Police Station", "Essential Services", 12.9702, 77.7491, "Bengaluru"),



    # ==================== KERALA ====================

    # Metro Stations (Kochi Metro & Kochi Water Metro)

    ("Aluva Metro Station (Kochi Metro)", "Metro Station", 10.1098, 76.3533, "Kerala"),

    ("Kalamassery Metro Station (Kochi Metro)", "Metro Station", 10.0531, 76.3214, "Kerala"),

    ("CUSAT Metro Station (Kochi Metro)", "Metro Station", 10.0438, 76.3184, "Kerala"),

    ("Edappally Metro Station (LuLu Mall)", "Metro Station", 10.0248, 76.3075, "Kerala"),

    ("Changampuzha Park Metro Station", "Metro Station", 10.0152, 76.3051, "Kerala"),

    ("Palarivattom Metro Station", "Metro Station", 10.0076, 76.3052, "Kerala"),

    ("JLN Stadium Kaloor Metro Station", "Metro Station", 9.9981, 76.3005, "Kerala"),

    ("Kaloor Metro Station", "Metro Station", 9.9932, 76.2941, "Kerala"),

    ("MG Road Kochi Metro Station", "Metro Station", 9.9754, 76.2845, "Kerala"),

    ("Maharaja's College Metro Station", "Metro Station", 9.9698, 76.2842, "Kerala"),

    ("Ernakulam South Railway Station Metro", "Metro Station", 9.9678, 76.2882, "Kerala"),

    ("Kadavanthra Metro Station", "Metro Station", 9.9674, 76.2991, "Kerala"),

    ("Vyttila Mobility Hub Metro Station", "Metro Station", 9.9671, 76.3204, "Kerala"),

    ("Tripunithura Railway Terminal Metro Station", "Metro Station", 9.9431, 76.3512, "Kerala"),

    ("High Court Water Metro Terminal Kochi", "Metro Station", 9.9821, 76.2754, "Kerala"),

    ("Fort Kochi Water Metro Terminal", "Metro Station", 9.9672, 76.2421, "Kerala"),

    ("Vypeen Water Metro Terminal", "Metro Station", 9.9854, 76.2482, "Kerala"),

    ("Cheranallur Water Metro Terminal", "Metro Station", 10.0421, 76.2801, "Kerala"),



    # Railway Stations (Kerala)

    ("Ernakulam Junction (South) Railway Station", "Railway Station", 9.9674, 76.2891, "Kerala"),

    ("Ernakulam Town (North) Railway Station", "Railway Station", 9.9942, 76.2912, "Kerala"),

    ("Thiruvananthapuram Central Railway Station", "Railway Station", 8.4871, 76.9532, "Kerala"),

    ("Kochuveli Railway Station (Trivandrum)", "Railway Station", 8.5142, 76.9012, "Kerala"),

    ("Kozhikode (Calicut) Main Railway Station", "Railway Station", 11.2481, 75.7832, "Kerala"),

    ("Thrissur Junction Railway Station", "Railway Station", 10.5181, 76.2132, "Kerala"),

    ("Aluva Railway Station", "Railway Station", 10.1082, 76.3541, "Kerala"),

    ("Kollam Junction Railway Station", "Railway Station", 8.8872, 76.5982, "Kerala"),

    ("Kottayam Railway Station", "Railway Station", 9.5872, 76.5312, "Kerala"),

    ("Kannur Main Railway Station", "Railway Station", 11.8741, 75.3721, "Kerala"),



    # Airports (Kerala)

    ("Cochin International Airport (COK) Nedumbassery", "Airport", 10.1556, 76.3912, "Kerala"),

    ("Trivandrum International Airport (TRV)", "Airport", 8.4821, 76.9201, "Kerala"),

    ("Calicut International Airport (CCJ) Karipur", "Airport", 11.1362, 75.9554, "Kerala"),

    ("Kannur International Airport (CNN) Mattannur", "Airport", 11.9174, 75.5482, "Kerala"),



    # Education (Kerala)

    ("Cochin University of Science and Technology (CUSAT)", "Education", 10.0441, 76.3261, "Kerala"),

    ("National Institute of Technology (NIT) Calicut", "Education", 11.3214, 75.9341, "Kerala"),

    ("Indian Institute of Management (IIM) Kozhikode", "Education", 11.2912, 75.8741, "Kerala"),

    ("College of Engineering Trivandrum (CET)", "Education", 8.5451, 76.9062, "Kerala"),

    ("Govt Engineering College Thrissur (GECT)", "Education", 10.5541, 76.2241, "Kerala"),

    ("Rajagiri School of Engineering & Technology (RSET) Kakkanad", "Education", 9.9932, 76.3571, "Kerala"),

    ("Govt Medical College Thiruvananthapuram", "Education", 8.5241, 76.9281, "Kerala"),

    ("Govt Medical College Kozhikode", "Education", 11.2712, 75.8391, "Kerala"),

    ("The Choice School Tripunithura Kochi", "Education", 9.9481, 76.3512, "Kerala"),

    ("Loyola School Sreekariyam Trivandrum", "Education", 8.5491, 76.9142, "Kerala"),



    # Healthcare (Kerala)

    ("Amrita Hospital (AIMS) Edappally Kochi", "Healthcare", 10.0321, 76.2921, "Kerala"),

    ("Aster Medcity Cheranallur Kochi", "Healthcare", 10.0482, 76.2781, "Kerala"),

    ("Medical Trust Hospital MG Road Kochi", "Healthcare", 9.9632, 76.2874, "Kerala"),

    ("Lisie Hospital Kaloor Kochi", "Healthcare", 9.9912, 76.2921, "Kerala"),

    ("KIMSHEALTH Anayara Trivandrum", "Healthcare", 8.5081, 76.9124, "Kerala"),

    ("Aster MIMS Hospital Kozhikode", "Healthcare", 11.2421, 75.8012, "Kerala"),

    ("Baby Memorial Hospital Calicut", "Healthcare", 11.2612, 75.7981, "Kerala"),

    ("Jubilee Mission Medical College Thrissur", "Healthcare", 10.5281, 76.2274, "Kerala"),

    ("Rajagiri Hospital Chunangamvely Aluva", "Healthcare", 10.1012, 76.3812, "Kerala"),

    ("VPS Lakeshore Hospital Maradu Nettoor", "Healthcare", 9.9271, 76.3142, "Kerala"),



    # Transportation (Kerala)

    ("Vyttila Mobility Hub Bus & Water Terminal Kochi", "Transportation", 9.9678, 76.3218, "Kerala"),

    ("KSRTC Central Bus Station Thampanoor Trivandrum", "Transportation", 8.4881, 76.9521, "Kerala"),

    ("KSRTC Central Bus Terminal Mavoor Road Kozhikode", "Transportation", 11.2581, 75.7891, "Kerala"),

    ("KSRTC Ernakulam Bus Stand Karikkamuri", "Transportation", 9.9712, 76.2891, "Kerala"),

    ("KSRTC Bus Terminal Thrissur", "Transportation", 10.5181, 76.2151, "Kerala"),

    ("Aluva Private & KSRTC Bus Station", "Transportation", 10.1089, 76.3548, "Kerala"),



    # Shopping (Kerala)

    ("LuLu International Shopping Mall Edappally Kochi", "Shopping", 10.0271, 76.3081, "Kerala"),

    ("LuLu Mall Akkulam Thiruvananthapuram", "Shopping", 8.5142, 76.8981, "Kerala"),

    ("Centre Square Mall MG Road Kochi", "Shopping", 9.9782, 76.2841, "Kerala"),

    ("Forum Mall Maradu Kochi", "Shopping", 9.9381, 76.3212, "Kerala"),

    ("HiLITE Mall Kozhikode Bypass", "Shopping", 11.2562, 75.8341, "Kerala"),

    ("Mall of Travancore Chakkai Trivandrum", "Shopping", 8.4891, 76.9241, "Kerala"),

    ("Sobha City Mall Puzhakkal Thrissur", "Shopping", 10.5512, 76.1891, "Kerala"),



    # Employment (Kerala)

    ("Infopark Kochi Phase 1 & 2 Kakkanad", "Employment", 10.0112, 76.3612, "Kerala"),

    ("Technopark Thiruvananthapuram Phase 1 Kazhakkoottam", "Employment", 8.5581, 76.8812, "Kerala"),

    ("Technopark Phase 3 SEZ Kazhakkoottam", "Employment", 8.5412, 76.8891, "Kerala"),

    ("Technocity Pallippuram Trivandrum", "Employment", 8.6012, 76.8481, "Kerala"),

    ("Cyberpark Calicut Palazhi", "Employment", 11.2481, 75.8441, "Kerala"),

    ("UL Cyberpark Nellikode Calicut", "Employment", 11.2512, 75.8391, "Kerala"),

    ("SmartCity Kochi Kakkanad", "Employment", 10.0051, 76.3684, "Kerala"),

    ("KINFRA Hi-Tech Park Kalamassery", "Employment", 10.0612, 76.3381, "Kerala"),



    # Recreation (Kerala)

    ("Marine Drive Walkway & Rainbow Bridge Kochi", "Recreation", 9.9812, 76.2758, "Kerala"),

    ("Shanghumukham Beach Trivandrum", "Recreation", 8.4791, 76.9112, "Kerala"),

    ("Kovalam Beach & Lighthouse", "Recreation", 8.3981, 76.9812, "Kerala"),

    ("Kozhikode Beach Promenade", "Recreation", 11.2541, 75.7701, "Kerala"),

    ("Fort Kochi Beach & Chinese Fishing Nets", "Recreation", 9.9681, 76.2412, "Kerala"),

    ("Napier Museum & Zoo Park Trivandrum", "Recreation", 8.5081, 76.9554, "Kerala"),



    # Essential Services (Kerala)

    ("High Court of Kerala Ernakulam", "Essential Services", 9.9824, 76.2761, "Kerala"),

    ("Kerala Police State Headquarters Vazhuthacaud Trivandrum", "Essential Services", 8.5001, 76.9601, "Kerala"),

    ("Kochi City Police Commissionerate Marine Drive", "Essential Services", 9.9781, 76.2764, "Kerala"),

    ("Kozhikode City Police Commissionerate Mananchira", "Essential Services", 11.2531, 75.7812, "Kerala"),

    ("Reserve Bank of India Regional Office Trivandrum", "Essential Services", 8.5021, 76.9531, "Kerala"),

    ("Ernakulam Civil Station & Collectorate Kakkanad", "Essential Services", 10.0154, 76.3478, "Kerala")

]



# Validate nearby-place records before writing the CSV.
place_columns = ["name", "category", "latitude", "longitude", "state"]
df_places = pd.DataFrame(places_data, columns=place_columns)
if df_places[place_columns].isnull().any().any():
    raise ValueError("nearby_places contains missing values")
if not df_places["latitude"].between(-90, 90).all():
    raise ValueError("Invalid latitude found in places_data")
if not df_places["longitude"].between(-180, 180).all():
    raise ValueError("Invalid longitude found in places_data")
if df_places["name"].duplicated().any():
    duplicates = df_places.loc[df_places["name"].duplicated(), "name"].tolist()
    raise ValueError(f"Duplicate nearby-place names found: {duplicates}")

places_csv_path = os.path.join(DATASET_DIR, "nearby_places.csv")

df_places.to_csv(places_csv_path, index=False)

print(f"Saved {len(df_places)} nearby places across Bengaluru & Kerala to {places_csv_path}")



# -------------------------------------------------------------

# 2. LOCALITY MAPPINGS & RATES FOR BENGALURU & KERALA

# -------------------------------------------------------------

locality_meta = {

    # BENGALURU LOCALITIES

    "Whitefield": {"coords": (12.9698, 77.7500), "rate": 7200, "state": "Bengaluru"},

    "Electronic City": {"coords": (12.8452, 77.6602), "rate": 5400, "state": "Bengaluru"},

    "Sarjapur Road": {"coords": (12.9103, 77.6850), "rate": 6900, "state": "Bengaluru"},

    "Indiranagar": {"coords": (12.9784, 77.6408), "rate": 12500, "state": "Bengaluru"},

    "Koramangala": {"coords": (12.9352, 77.6245), "rate": 12000, "state": "Bengaluru"},

    "Marathahalli": {"coords": (12.9569, 77.7011), "rate": 6800, "state": "Bengaluru"},

    "Hebbal": {"coords": (13.0358, 77.5971), "rate": 7800, "state": "Bengaluru"},

    "HSR Layout": {"coords": (12.9121, 77.6446), "rate": 8500, "state": "Bengaluru"},

    "Bellandur": {"coords": (12.9279, 77.6766), "rate": 8000, "state": "Bengaluru"},

    "JP Nagar": {"coords": (12.9063, 77.5857), "rate": 7400, "state": "Bengaluru"},

    "Jayanagar": {"coords": (12.9308, 77.5838), "rate": 10200, "state": "Bengaluru"},

    "Malleshwaram": {"coords": (13.0031, 77.5702), "rate": 10500, "state": "Bengaluru"},

    "Rajaji Nagar": {"coords": (12.9982, 77.5530), "rate": 9800, "state": "Bengaluru"},

    "Yelahanka": {"coords": (13.1007, 77.5963), "rate": 5800, "state": "Bengaluru"},

    "Thanisandra": {"coords": (13.0560, 77.6324), "rate": 6200, "state": "Bengaluru"},

    "Bannerghatta Road": {"coords": (12.8950, 77.5980), "rate": 6400, "state": "Bengaluru"},

    "KR Puram": {"coords": (13.0040, 77.6795), "rate": 5500, "state": "Bengaluru"},

    "Kengeri": {"coords": (12.9080, 77.4815), "rate": 4900, "state": "Bengaluru"},

    "Devanahalli": {"coords": (13.2483, 77.7126), "rate": 5200, "state": "Bengaluru"},

    "BTM Layout": {"coords": (12.9166, 77.6101), "rate": 7300, "state": "Bengaluru"},

    "Peenya": {"coords": (13.0300, 77.5200), "rate": 5800, "state": "Bengaluru"},

    "Bommanahalli": {"coords": (12.9000, 77.6240), "rate": 6800, "state": "Bengaluru"}, 

    "Vijayanagar": {"coords": (12.9719, 77.5360), "rate": 8500, "state": "Bengaluru"},

    "Basavanagudi": {"coords": (12.9406, 77.5680), "rate": 11000, "state": "Bengaluru"},

    "Banashankari": {"coords": (12.9255, 77.5640), "rate": 7800, "state": "Bengaluru"},

    "Uttarahalli": {"coords": (12.9068, 77.5520), "rate": 6200, "state": "Bengaluru"},

    "Rajarajeshwari Nagar": {"coords": (12.9274, 77.5150), "rate": 6800, "state": "Bengaluru"},

    "Nagarbhavi": {"coords": (12.9590, 77.5110), "rate": 6500, "state": "Bengaluru"},

    "Banaswadi": {"coords": (13.0141, 77.6510), "rate": 8200, "state": "Bengaluru"},

    "Hennur": {"coords": (13.0350, 77.6310), "rate": 7500, "state": "Bengaluru"},

    "Kalyan Nagar": {"coords": (13.0220, 77.6400), "rate": 9500, "state": "Bengaluru"},

    "Horamavu": {"coords": (13.0270, 77.6600), "rate": 6500, "state": "Bengaluru"},

    "Ramamurthy Nagar": {"coords": (13.0120, 77.6770), "rate": 6200, "state": "Bengaluru"},

    "Mahadevapura": {"coords": (12.9930, 77.6920), "rate": 8500, "state": "Bengaluru"},

    "Hoodi": {"coords": (12.9910, 77.7150), "rate": 7200, "state": "Bengaluru"},

    "Kadugodi": {"coords": (12.9960, 77.7580), "rate": 6500, "state": "Bengaluru"},

    "Brookefield": {"coords": (12.9690, 77.7150), "rate": 9000, "state": "Bengaluru"},

    "Varthur": {"coords": (12.9400, 77.7470), "rate": 6200, "state": "Bengaluru"},

    "Panathur": {"coords": (12.9350, 77.6950), "rate": 7500, "state": "Bengaluru"},

    "Domlur": {"coords": (12.9609, 77.6387), "rate": 11500, "state": "Bengaluru"},

    "Ulsoor": {"coords": (12.9810, 77.6200), "rate": 12000, "state": "Bengaluru"},

    "Frazer Town": {"coords": (12.9980, 77.6140), "rate": 11000, "state": "Bengaluru"},

    "RT Nagar": {"coords": (13.0190, 77.5960), "rate": 8500, "state": "Bengaluru"},

    "Sadashivanagar": {"coords": (13.0060, 77.5810), "rate": 16000, "state": "Bengaluru"},

    "Dollars Colony": {"coords": (13.0380, 77.5710), "rate": 14500, "state": "Bengaluru"},

    "Arekere": {"coords": (12.8850, 77.5960), "rate": 6500, "state": "Bengaluru"},

    "Begur": {"coords": (12.8780, 77.6250), "rate": 6200, "state": "Bengaluru"},

    "Akshaya Nagar": {"coords": (12.8720, 77.6090), "rate": 6000, "state": "Bengaluru"},

    "Attibele": {"coords": (12.7770, 77.7700), "rate": 4200, "state": "Bengaluru"},

    "Electronic City Phase 2": {"coords": (12.8390, 77.6770), "rate": 5100, "state": "Bengaluru"},



    # KERALA LOCALITIES

    # Kochi / Ernakulam

    "Kakkanad (Infopark)": {"coords": (10.0159, 76.3419), "rate": 6500, "state": "Kerala"},

    "Marine Drive Kochi": {"coords": (9.9814, 76.2758), "rate": 12800, "state": "Kerala"},

    "Panampilly Nagar": {"coords": (9.9632, 76.2941), "rate": 10500, "state": "Kerala"},

    "Edappally (LuLu Mall)": {"coords": (10.0248, 76.3075), "rate": 7800, "state": "Kerala"},

    "Kaloor": {"coords": (9.9932, 76.2941), "rate": 7200, "state": "Kerala"},

    "Vyttila": {"coords": (9.9671, 76.3204), "rate": 7500, "state": "Kerala"},

    "Aluva": {"coords": (10.1076, 76.3516), "rate": 5600, "state": "Kerala"},

    "Palarivattom": {"coords": (10.0076, 76.3052), "rate": 7100, "state": "Kerala"},

    "Thrikkakara": {"coords": (10.0381, 76.3312), "rate": 6100, "state": "Kerala"},

    "Kalamassery": {"coords": (10.0531, 76.3214), "rate": 5800, "state": "Kerala"},

    "Tripunithura": {"coords": (9.9482, 76.3421), "rate": 5900, "state": "Kerala"},

    "Kadavanthra": {"coords": (9.9674, 76.2991), "rate": 8200, "state": "Kerala"},

    "Fort Kochi": {"coords": (9.9654, 76.2421), "rate": 8900, "state": "Kerala"},

    "Nedumbassery (Airport)": {"coords": (10.1556, 76.3912), "rate": 4800, "state": "Kerala"},

    "Cheranallur": {"coords": (10.0482, 76.2781), "rate": 5500, "state": "Kerala"},



    # Thiruvananthapuram (Trivandrum)

    "Kazhakkoottam (Technopark)": {"coords": (8.5686, 76.8731), "rate": 6800, "state": "Kerala"},

    "Kowdiar": {"coords": (8.5241, 76.9602), "rate": 11500, "state": "Kerala"},

    "Pattom": {"coords": (8.5204, 76.9421), "rate": 8400, "state": "Kerala"},

    "Vellayambalam": {"coords": (8.5142, 76.9581), "rate": 9200, "state": "Kerala"},

    "Sasthamangalam": {"coords": (8.5081, 76.9682), "rate": 8500, "state": "Kerala"},

    "Medical College Trivandrum": {"coords": (8.5241, 76.9281), "rate": 7600, "state": "Kerala"},

    "Karyavattom": {"coords": (8.5632, 76.8841), "rate": 5900, "state": "Kerala"},

    "Technocity (Pallippuram)": {"coords": (8.6012, 76.8481), "rate": 5100, "state": "Kerala"},

    "Thampanoor": {"coords": (8.4871, 76.9532), "rate": 7800, "state": "Kerala"},

    "Sreekariyam": {"coords": (8.5491, 76.9142), "rate": 6200, "state": "Kerala"},



    # Kozhikode (Calicut)

    "Calicut Cyberpark (Palazhi)": {"coords": (11.2481, 75.8441), "rate": 6300, "state": "Kerala"},

    "Mavoor Road Calicut": {"coords": (11.2581, 75.7891), "rate": 7900, "state": "Kerala"},

    "HiLITE City Calicut": {"coords": (11.2562, 75.8341), "rate": 7400, "state": "Kerala"},

    "Thondayad Bypass Calicut": {"coords": (11.2612, 75.8124), "rate": 6600, "state": "Kerala"},

    "Nadakkavu Calicut": {"coords": (11.2694, 75.7781), "rate": 7200, "state": "Kerala"},

    "Calicut Beach Road": {"coords": (11.2541, 75.7701), "rate": 8500, "state": "Kerala"},



    # Palakkad

    "Palakkad Town": {"coords": (10.7867, 76.6548), "rate": 7200, "state": "Kerala"},

    "Olavakkode": {"coords": (10.8000, 76.6460), "rate": 5800, "state": "Kerala"},

    "Shoranur": {"coords": (10.7620, 76.2700), "rate": 5200, "state": "Kerala"},

    "Ottapalam": {"coords": (10.7730, 76.3770), "rate": 5500, "state": "Kerala"},

    "Mannarkkad": {"coords": (10.9920, 76.4650), "rate": 4800, "state": "Kerala"},

    "Chittur": {"coords": (10.7000, 76.7470), "rate": 4500, "state": "Kerala"},

    "Pattambi": {"coords": (10.8050, 76.1950), "rate": 4900, "state": "Kerala"},

    "Alathur": {"coords": (10.6560, 76.5430), "rate": 4700, "state": "Kerala"},



    # Malappuram

    "Malappuram Town": {"coords": (11.0510, 76.0711), "rate": 6800, "state": "Kerala"},

    "Manjeri": {"coords": (11.1200, 76.1190), "rate": 6200, "state": "Kerala"},

    "Perinthalmanna": {"coords": (10.9770, 76.2250), "rate": 6500, "state": "Kerala"},

    "Tirur": {"coords": (10.9140, 75.9230), "rate": 6200, "state": "Kerala"},

    "Ponnani": {"coords": (10.7670, 75.9250), "rate": 5500, "state": "Kerala"},

    "Kottakkal": {"coords": (10.9990, 75.9990), "rate": 6500, "state": "Kerala"},

    "Nilambur": {"coords": (11.2800, 76.2250), "rate": 4800, "state": "Kerala"},

    "Kondotty": {"coords": (11.1450, 75.9640), "rate": 5600, "state": "Kerala"},



     # Kannur

    "Kannur Town": {"coords": (11.8745, 75.3704), "rate": 8500, "state": "Kerala"},

    "Thalassery": {"coords": (11.7480, 75.4890), "rate": 7500, "state": "Kerala"},

    "Payyannur": {"coords": (12.0940, 75.2020), "rate": 5800, "state": "Kerala"},

    "Taliparamba": {"coords": (12.0410, 75.3590), "rate": 5500, "state": "Kerala"},

    "Mattanur": {"coords": (11.9300, 75.5710), "rate": 5200, "state": "Kerala"},

    "Koothuparamba": {"coords": (11.8310, 75.5640), "rate": 4800, "state": "Kerala"},

    "Iritty": {"coords": (11.9850, 75.6740), "rate": 4500, "state": "Kerala"},

    "Panoor": {"coords": (11.7530, 75.5710), "rate": 4700, "state": "Kerala"},



    # Kasaragod



    "Kasaragod Town": {"coords": (12.4997, 74.9870), "rate": 6500, "state": "Kerala"},

    "Kanhangad": {"coords": (12.3080, 75.0960), "rate": 5800, "state": "Kerala"},

    "Nileshwaram": {"coords": (12.2570, 75.1350), "rate": 4800, "state": "Kerala"},

    "Uppala": {"coords": (12.6820, 74.9140), "rate": 4500, "state": "Kerala"},

    "Manjeshwar": {"coords": (12.7130, 74.8890), "rate": 4200, "state": "Kerala"},

    "Bekal": {"coords": (12.3910, 75.0340), "rate": 6500, "state": "Kerala"},

    "Periya": {"coords": (12.3900, 75.1200), "rate": 3800, "state": "Kerala"},





    # Wayanad

    "Kalpetta": {"coords": (11.6100, 76.0830), "rate": 5500, "state": "Kerala"},

    "Sulthan Bathery": {"coords": (11.6640, 76.2580), "rate": 5200, "state": "Kerala"},

    "Mananthavady": {"coords": (11.8000, 76.0010), "rate": 4500, "state": "Kerala"},

    "Meppadi": {"coords": (11.5530, 76.1270), "rate": 4200, "state": "Kerala"},

    "Vythiri": {"coords": (11.5510, 76.0380), "rate": 5000, "state": "Kerala"},

    "Panamaram": {"coords": (11.7410, 76.0750), "rate": 3800, "state": "Kerala"},



    # Kottayam



    "Kottayam Town": {"coords": (9.5916, 76.5222), "rate": 8500, "state": "Kerala"},

    "Changanassery": {"coords": (9.4420, 76.5410), "rate": 6500, "state": "Kerala"},

    "Pala": {"coords": (9.7170, 76.6840), "rate": 6200, "state": "Kerala"},

    "Vaikom": {"coords": (9.7480, 76.3960), "rate": 5500, "state": "Kerala"},

    "Ettumanoor": {"coords": (9.6700, 76.5600), "rate": 6500, "state": "Kerala"},

    "Erattupetta": {"coords": (9.6870, 76.7780), "rate": 4500, "state": "Kerala"},

    "Kuravilangad": {"coords": (9.7560, 76.5600), "rate": 4200, "state": "Kerala"},





    # Alappuzha

    "Alappuzha Town": {"coords": (9.4981, 76.3388), "rate": 8500, "state": "Kerala"},

    "Cherthala": {"coords": (9.6850, 76.3390), "rate": 6200, "state": "Kerala"},

    "Kayamkulam": {"coords": (9.1820, 76.5000), "rate": 5800, "state": "Kerala"},

    "Mavelikkara": {"coords": (9.2600, 76.5560), "rate": 5500, "state": "Kerala"},

    "Haripad": {"coords": (9.2880, 76.4590), "rate": 4800, "state": "Kerala"},

    "Chengannur": {"coords": (9.3170, 76.6150), "rate": 6000, "state": "Kerala"},

    "Ambalappuzha": {"coords": (9.3850, 76.3700), "rate": 5200, "state": "Kerala"},



    # Pathanamthitta

    "Pathanamthitta Town": {"coords": (9.2648, 76.7870), "rate": 5800, "state": "Kerala"},

    "Thiruvalla": {"coords": (9.3830, 76.5740), "rate": 7500, "state": "Kerala"},

    "Adoor": {"coords": (9.1550, 76.7310), "rate": 5200, "state": "Kerala"},

    "Pandalam": {"coords": (9.2240, 76.6690), "rate": 4800, "state": "Kerala"},

    "Ranni": {"coords": (9.3820, 76.8150), "rate": 4200, "state": "Kerala"},

    "Kozhencherry": {"coords": (9.3260, 76.7040), "rate": 5000, "state": "Kerala"},

    "Konni": {"coords": (9.2240, 76.8490), "rate": 4300, "state": "Kerala"},



    # Kollam

    "Kollam Town": {"coords": (8.8932, 76.6141), "rate": 8500, "state": "Kerala"},

    "Kottarakkara": {"coords": (9.0010, 76.7750), "rate": 5800, "state": "Kerala"},

    "Punalur": {"coords": (9.0190, 76.9240), "rate": 4800, "state": "Kerala"},

    "Karunagappally": {"coords": (9.0570, 76.5360), "rate": 5500, "state": "Kerala"},

    "Paravur Kollam": {"coords": (8.7940, 76.6660), "rate": 6200, "state": "Kerala"},

    "Chathannoor": {"coords": (8.8580, 76.7240), "rate": 4500, "state": "Kerala"},

    "Anchal": {"coords": (8.9250, 76.9090), "rate": 4200, "state": "Kerala"},







    # Idukki

    "Thodupuzha": {"coords": (9.8940, 76.7180), "rate": 5800, "state": "Kerala"},

    "Kattappana": {"coords": (9.7510, 77.1170), "rate": 4500, "state": "Kerala"},

    "Nedumkandam": {"coords": (9.8380, 77.1650), "rate": 4200, "state": "Kerala"},

    "Adimali": {"coords": (10.0120, 76.9550), "rate": 4800, "state": "Kerala"},

    "Munnar": {"coords": (10.0889, 77.0595), "rate": 8500, "state": "Kerala"},

    "Vagamon": {"coords": (9.6860, 76.9030), "rate": 6500, "state": "Kerala"},

    "Kumily": {"coords": (9.6030, 77.1680), "rate": 5500, "state": "Kerala"},

    # Thrissur

    "Thrissur Swaraj Round": {"coords": (10.5276, 76.2144), "rate": 10500, "state": "Kerala"},

    "Punkunnam Thrissur": {"coords": (10.5410, 76.2180), "rate": 8200, "state": "Kerala"},

    "Irinjalakuda": {"coords": (10.3420, 76.2110), "rate": 6200, "state": "Kerala"},

    "Chalakudy": {"coords": (10.3070, 76.3380), "rate": 6500, "state": "Kerala"},

    "Kunnamkulam": {"coords": (10.6500, 76.0830), "rate": 5800, "state": "Kerala"},

    "Guruvayur": {"coords": (10.5940, 76.0370), "rate": 8500, "state": "Kerala"},

    "Kodungallur": {"coords": (10.2220, 76.1990), "rate": 5800, "state": "Kerala"},

    "Chavakkad": {"coords": (10.5330, 76.0480), "rate": 6200, "state": "Kerala"},

}



#  -------------------------------------------------------------

# 3. GENERATE HOUSING DATASET (BENGALURU & KERALA PROPERTIES)

# -------------------------------------------------------------

random.seed(42)

np.random.seed(42)



area_types = ["Super built-up Area", "Built-up Area", "Plot Area", "Carpet Area"]

area_weights = [0.65, 0.20, 0.12, 0.03]



builders_bengaluru = ["Prestige Group", "Sobha Developers", "Brigade Enterprises", "Godrej Properties", "Puravankara", "Salarpuria Sattva"]

builders_kerala = ["Asset Homes", "Skyline Builders", "Confident Group", "Hilite Realtors", "Sobha City Kochi", "Abad Builders", "Artech Realtors", "SI Homes"]



rows = []

num_samples = 4800



# Validate locality metadata. Rates are illustrative INR per sq. ft.
for locality, meta in locality_meta.items():
    if not isinstance(meta.get("coords"), tuple) or len(meta["coords"]) != 2:
        raise ValueError(f"Invalid coordinates for locality: {locality}")
    lat, lon = meta["coords"]
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f"Coordinates out of range for locality: {locality}")
    if not isinstance(meta.get("rate"), (int, float)) or meta["rate"] <= 0:
        raise ValueError(f"Invalid rate for locality: {locality}")
    if meta.get("state") not in {"Bengaluru", "Kerala"}:
        raise ValueError(f"Unexpected region label for locality: {locality}")

localities = list(locality_meta.keys())



for i in range(num_samples):

    loc = random.choice(localities)

    meta = locality_meta[loc]

    state = meta["state"]

    base_rate = meta["rate"]



    area_type = random.choices(area_types, weights=area_weights)[0]

    bhk = random.choices([1, 2, 3, 4, 5], weights=[0.08, 0.44, 0.36, 0.09, 0.03])[0]

    size_str = f"{bhk} BHK"



    if bhk == 1:

        sqft = int(np.random.normal(630, 90))

        sqft = max(420, min(850, sqft))

        bath = 1

        balcony = random.choice([0, 1])

    elif bhk == 2:

        sqft = int(np.random.normal(1140, 140))

        sqft = max(800, min(1480, sqft))

        bath = random.choices([1, 2, 3], weights=[0.08, 0.84, 0.08])[0]

        balcony = random.choices([1, 2, 3], weights=[0.35, 0.55, 0.10])[0]

    elif bhk == 3:

        sqft = int(np.random.normal(1700, 220))

        sqft = max(1300, min(2500, sqft))

        bath = random.choices([2, 3, 4], weights=[0.12, 0.80, 0.08])[0]

        balcony = random.choices([1, 2, 3], weights=[0.20, 0.60, 0.20])[0]

    elif bhk == 4:

        sqft = int(np.random.normal(2650, 420))

        sqft = max(2100, min(4200, sqft))

        bath = random.choices([3, 4, 5], weights=[0.15, 0.70, 0.15])[0]

        balcony = random.choices([2, 3], weights=[0.4, 0.6])[0]

    else:

        sqft = int(np.random.normal(3800, 600))

        sqft = max(3000, min(6500, sqft))

        bath = random.choices([4, 5, 6], weights=[0.2, 0.6, 0.2])[0]

        balcony = random.choices([2, 3, 4], weights=[0.3, 0.5, 0.2])[0]



    type_mod = 1.05 if "Super" in area_type else (1.0 if "Built-up" in area_type else 0.92)

    variance = random.uniform(0.90, 1.10)

    total_inr = sqft * base_rate * type_mod * variance

    price_lakhs = round(total_inr / 100000.0, 2)



    avail = "Ready To Move" if random.random() > 0.22 else "Under Construction"

    society = random.choice(builders_kerala if state == "Kerala" else builders_bengaluru)



    rows.append({

        "state": state,

        "area_type": area_type,

        "availability": avail,

        "location": loc,

        "size": size_str,

        "society": society,

        "total_sqft": sqft,

        "bath": bath,

        "balcony": balcony,

        "price": price_lakhs

    })



df_housing = pd.DataFrame(rows)

# Final dataset checks.
required_columns = [
    "state", "area_type", "availability", "location", "size",
    "society", "total_sqft", "bath", "balcony", "price"
]
missing_columns = sorted(set(required_columns) - set(df_housing.columns))
if missing_columns:
    raise ValueError(f"Housing dataset is missing columns: {missing_columns}")
if df_housing[required_columns].isnull().any().any():
    raise ValueError("Housing dataset contains missing values")
if (df_housing["total_sqft"] <= 0).any() or (df_housing["price"] <= 0).any():
    raise ValueError("Housing dataset contains non-positive area or price")
if not set(df_housing["location"]).issubset(set(locality_meta)):
    raise ValueError("Housing dataset contains an unknown locality")

housing_csv_path = os.path.join(DATASET_DIR, "Real_Estate_House_Data.csv")

df_housing.to_csv(housing_csv_path, index=False)

print(f"Saved {len(df_housing)} housing records (Bengaluru: {len(df_housing[df_housing['state']=='Bengaluru'])}, Kerala: {len(df_housing[df_housing['state']=='Kerala'])}) to {housing_csv_path}")
