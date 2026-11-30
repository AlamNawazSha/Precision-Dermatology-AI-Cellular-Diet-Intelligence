"""
PulseAI - Healthcare Providers & Hospital Directory
Contains curated specialist doctors, multi-specialty hospital infrastructure,
and geographic distance calculation (Haversine formula) for nearby hospital locator.
"""
import math

# City coordinate anchors for default or manual location selection
CITY_COORDINATES = {
    "Delhi NCR": (28.6139, 77.2090),
    "Mumbai": (19.0760, 72.8777),
    "Bangalore": (12.9716, 77.5946),
    "Hyderabad": (17.3850, 78.4867),
    "Chennai": (13.0827, 80.2707),
    "Kolkata": (22.5726, 88.3639),
    "Pune": (18.5204, 73.8567)
}

DOCTORS = [
    {
        "id": "doc-cardio-1",
        "name": "Dr. Rajesh Sharma",
        "title": "Senior Interventional Cardiologist",
        "specialty": "Cardiologist",
        "department": "Cardiology & Vascular Medicine",
        "qualifications": "MBBS, MD (Medicine), DM (Cardiology), FACC",
        "experience_years": 19,
        "rating": 4.9,
        "reviews_count": 348,
        "hospital": "Apollo Heart Institute & Multi-Specialty",
        "location": "Mathura Road, New Delhi",
        "city": "Delhi NCR",
        "fee": 1200,
        "available_days": "Mon - Sat",
        "timing": "09:30 AM - 02:00 PM",
        "next_slot": "Today, 04:30 PM",
        "modes": ["Video Call", "In-Clinic Visit"],
        "bio": "Specializes in coronary angiography, acute coronary syndromes, angina, hypertension management, and heart failure.",
        "symptoms_handled": ["chest pain", "shortness of breath", "palpitations", "high blood pressure", "dizziness", "arrhythmia", "cardiac"]
    },
    {
        "id": "doc-cardio-2",
        "name": "Dr. Meera Nambiar",
        "title": "Consultant Cardiologist & Electrophysiologist",
        "specialty": "Cardiologist",
        "department": "Cardiology & Rhythm Disorders",
        "qualifications": "MBBS, MD, DNB (Cardiology), FHRS",
        "experience_years": 15,
        "rating": 4.8,
        "reviews_count": 280,
        "hospital": "Fortis Escorts Heart Institute",
        "location": "Okhla Road, New Delhi",
        "city": "Delhi NCR",
        "fee": 1100,
        "available_days": "Mon - Fri",
        "timing": "10:00 AM - 04:00 PM",
        "next_slot": "Tomorrow, 11:00 AM",
        "modes": ["Video Call", "In-Clinic Visit"],
        "bio": "Expert in arrhythmia, cardiac device therapy, ECG abnormalities, and preventive cardiovascular medicine.",
        "symptoms_handled": ["palpitations", "rapid heartbeat", "chest tightness", "irregular pulse", "fatigue", "cardiac"]
    },
    {
        "id": "doc-derma-1",
        "name": "Dr. Ananya Sen",
        "title": "Chief Dermatologist & Cutaneous Specialist",
        "specialty": "Dermatologist",
        "department": "Dermatology & Skin Biology",
        "qualifications": "MBBS, MD (Dermatology, Venereology & Leprosy), FAAD",
        "experience_years": 14,
        "rating": 4.9,
        "reviews_count": 420,
        "hospital": "Max Super Specialty Hospital (Skin Institute)",
        "location": "Saket, New Delhi",
        "city": "Delhi NCR",
        "fee": 1000,
        "available_days": "Mon - Sat",
        "timing": "11:00 AM - 06:00 PM",
        "next_slot": "Today, 05:00 PM",
        "modes": ["Video Call", "In-Clinic Visit"],
        "bio": "Pioneer in clinical dermatology, inflammatory skin disorders (eczema, psoriasis), chronic urticaria, and mole screening.",
        "symptoms_handled": ["rash", "itching", "skin redness", "eczema", "psoriasis", "hives", "acne", "mole", "dermatitis", "skin"]
    },
    {
        "id": "doc-derma-2",
        "name": "Dr. Rohan Kulkarni",
        "title": "Consultant Dermatologist & Dermatosurgeon",
        "specialty": "Dermatologist",
        "department": "Dermatology & Allergy Clinic",
        "qualifications": "MBBS, DVD, DNB (Dermatology)",
        "experience_years": 12,
        "rating": 4.8,
        "reviews_count": 215,
        "hospital": "Apollo Specialty Hospitals",
        "location": "Bandra West, Mumbai",
        "city": "Mumbai",
        "fee": 950,
        "available_days": "Tue - Sun",
        "timing": "10:30 AM - 03:30 PM",
        "next_slot": "Tomorrow, 02:00 PM",
        "modes": ["Video Call", "In-Clinic Visit"],
        "bio": "Focuses on fungal infections (tinea, ringworm), acne vulgaris, contact allergies, and autoimmune dermatological conditions.",
        "symptoms_handled": ["rash", "itching", "scaling", "ringworm", "fungal infection", "skin breakout", "skin"]
    },
    {
        "id": "doc-endo-1",
        "name": "Dr. Vikram Malhotra",
        "title": "Director of Endocrinology & Metabolic Medicine",
        "specialty": "Endocrinologist",
        "department": "Endocrinology & Thyroid Care",
        "qualifications": "MBBS, MD (Medicine), DM (Endocrinology), FRCP",
        "experience_years": 18,
        "rating": 4.9,
        "reviews_count": 390,
        "hospital": "Medanta - The Medicity (Endocrine Wing)",
        "location": "Sector 38, Gurugram",
        "city": "Delhi NCR",
        "fee": 1300,
        "available_days": "Mon - Fri",
        "timing": "09:00 AM - 03:00 PM",
        "next_slot": "Today, 03:30 PM",
        "modes": ["Video Call", "In-Clinic Visit"],
        "bio": "Nationally acclaimed specialist in hypothyroidism (Hashimoto's), hyperthyroidism (Graves'), goiter, thyroid nodules, and hormonal balance.",
        "symptoms_handled": ["tsh", "thyroid", "cold intolerance", "heat intolerance", "weight gain", "weight loss", "goiter", "swollen neck", "fatigue", "hair loss"]
    },
    {
        "id": "doc-endo-2",
        "name": "Dr. Sunita Reddy",
        "title": "Senior Consultant Endocrinologist",
        "specialty": "Endocrinologist",
        "department": "Thyroid & Diabetes Specialty Center",
        "qualifications": "MBBS, MD, DNB (Endocrinology), FACE",
        "experience_years": 13,
        "rating": 4.8,
        "reviews_count": 260,
        "hospital": "Manipal Hospitals (Endocrine Clinic)",
        "location": "Old Airport Road, Bangalore",
        "city": "Bangalore",
        "fee": 1050,
        "available_days": "Mon - Sat",
        "timing": "10:00 AM - 04:30 PM",
        "next_slot": "Tomorrow, 10:30 AM",
        "modes": ["Video Call", "In-Clinic Visit"],
        "bio": "Expert in subclinical thyroid disease, thyroid antibody profiling, gestational thyroid disorders, and metabolic health.",
        "symptoms_handled": ["thyroid", "tsh elevated", "sluggishness", "weight gain", "hand tremors", "cold hands", "hormonal"]
    },
    {
        "id": "doc-pulmo-1",
        "name": "Dr. Arvind Swaminathan",
        "title": "Senior Pulmonologist & Chest Physician",
        "specialty": "Pulmonologist",
        "department": "Pulmonology & Respiratory Care",
        "qualifications": "MBBS, MD (Pulmonary Medicine), FCCP",
        "experience_years": 16,
        "rating": 4.8,
        "reviews_count": 310,
        "hospital": "Apollo Specialty Hospitals",
        "location": "Greams Road, Chennai",
        "city": "Chennai",
        "fee": 1000,
        "available_days": "Mon - Sat",
        "timing": "10:00 AM - 05:00 PM",
        "next_slot": "Today, 06:00 PM",
        "modes": ["Video Call", "In-Clinic Visit"],
        "bio": "Specializes in bronchitis, bronchial asthma, COPD, pneumonia, wheezing, and post-viral persistent cough.",
        "symptoms_handled": ["cough", "wheezing", "chest congestion", "shortness of breath", "sore throat", "respiratory", "bronchitis"]
    },
    {
        "id": "doc-gastro-1",
        "name": "Dr. Priyanka Kapoor",
        "title": "Consultant Gastroenterologist & Hepatologist",
        "specialty": "Gastroenterologist",
        "department": "Gastroenterology & Digestive Diseases",
        "qualifications": "MBBS, MD, DM (Gastroenterology)",
        "experience_years": 12,
        "rating": 4.9,
        "reviews_count": 275,
        "hospital": "Kokilaben Dhirubhai Ambani Hospital",
        "location": "Andheri West, Mumbai",
        "city": "Mumbai",
        "fee": 1100,
        "available_days": "Mon - Fri",
        "timing": "09:30 AM - 02:30 PM",
        "next_slot": "Tomorrow, 11:30 AM",
        "modes": ["Video Call", "In-Clinic Visit"],
        "bio": "Expert in gastroenteritis, GERD, acid peptic disorders, irritable bowel syndrome, and food poisoning recovery.",
        "symptoms_handled": ["stomach pain", "vomiting", "diarrhea", "heartburn", "acid reflux", "nausea", "indigestion"]
    },
    {
        "id": "doc-gp-1",
        "name": "Dr. Amitava Mukherjee",
        "title": "Senior Consultant Physician & Internist",
        "specialty": "General Physician",
        "department": "Internal Medicine & Primary Care",
        "qualifications": "MBBS, MD (General Medicine)",
        "experience_years": 21,
        "rating": 4.9,
        "reviews_count": 510,
        "hospital": "AMRI Hospitals / PulseAI Primary Care",
        "location": "Salt Lake, Kolkata",
        "city": "Kolkata",
        "fee": 750,
        "available_days": "All 7 Days",
        "timing": "08:30 AM - 08:00 PM",
        "next_slot": "Today, 02:00 PM",
        "modes": ["Video Call", "In-Clinic Visit"],
        "bio": "Comprehensive diagnosis of acute viral fevers, common colds, flu syndromes, generalized body ache, and primary triages.",
        "symptoms_handled": ["fever", "chills", "body pain", "fatigue", "cold", "headache", "runny nose", "sneezing", "general"]
    },
    {
        "id": "doc-hepato-1",
        "name": "Dr. Arvind Soin",
        "title": "Chairman of Liver Transplantation & Regenerative Hepatology",
        "specialty": "Hepatologist",
        "department": "Hepatology & Liver Sciences",
        "qualifications": "MBBS, MS, FRCS (Edin), FRCS (Glasg), Cambridge Fellow",
        "experience_years": 28,
        "rating": 4.95,
        "reviews_count": 620,
        "hospital": "Medanta – The Medicity & HepatoAI Liver Center",
        "location": "Sector 38, Gurugram, Delhi NCR",
        "city": "Delhi NCR",
        "fee": 1500,
        "available_days": "Mon - Sat",
        "timing": "10:00 AM - 04:00 PM",
        "next_slot": "Today, 03:00 PM",
        "modes": ["Video Call", "In-Clinic Visit"],
        "bio": "Pioneer in clinical hepatology, cirrhosis staging, hepatitis B/C viral therapy, NAFLD / NASH, and liver biomarker triage.",
        "symptoms_handled": ["liver", "jaundice", "elevated bilirubin", "high alt", "high ast", "cirrhosis", "hepatitis", "fatty liver", "ascites", "hepatic"]
    },
    {
        "id": "doc-hepato-2",
        "name": "Dr. Neerav Goyal",
        "title": "Senior Consultant Hepatologist & Liver Transplant Specialist",
        "specialty": "Hepatologist",
        "department": "Institute of Liver, Bile & Pancreatic Sciences",
        "qualifications": "MBBS, MD, DNB (Gastroenterology & Hepatology)",
        "experience_years": 17,
        "rating": 4.85,
        "reviews_count": 390,
        "hospital": "Apollo Hospitals Institute of Liver Sciences",
        "location": "Bannerghatta Road, Bangalore",
        "city": "Bangalore",
        "fee": 1200,
        "available_days": "Mon - Fri",
        "timing": "09:30 AM - 03:30 PM",
        "next_slot": "Tomorrow, 10:00 AM",
        "modes": ["Video Call", "In-Clinic Visit"],
        "bio": "Expert in biomarker evaluation, abnormal liver function tests (LFTs), hepatic fibrosis, and portal hypertension management.",
        "symptoms_handled": ["liver disease", "jaundice", "dark urine", "pale stool", "elevated enzymes", "liver enzymes", "hepatic", "fatigue", "abdominal swelling"]
    }
]

HOSPITALS = [
    {
        "id": "hosp-delhi-1",
        "name": "Apollo Hospitals & Heart Center",
        "category": "Multi-Specialty & Cardiac Institute",
        "city": "Delhi NCR",
        "lat": 28.5355,
        "lon": 77.2833,
        "address": "Delhi Mathura Road, Sarita Vihar, New Delhi - 110076",
        "emergency_phone": "+91 11 2692 5858",
        "ambulance": "1066",
        "icu_beds": 120,
        "rating": 4.8,
        "specialties": ["cardiac", "thyroid", "liver", "emergency", "multi-specialty"],
        "highlights": ["24/7 Primary Angioplasty / Cath Lab", "Level 1 Trauma Center", "Advanced Endocrine Lab"]
    },
    {
        "id": "hosp-delhi-2",
        "name": "Fortis Escorts Heart Institute",
        "category": "Premier Cardiac Center of Excellence",
        "city": "Delhi NCR",
        "lat": 28.5603,
        "lon": 77.2778,
        "address": "Okhla Road, New Friends Colony, New Delhi - 110025",
        "emergency_phone": "+91 11 4713 5000",
        "ambulance": "105010",
        "icu_beds": 95,
        "rating": 4.9,
        "specialties": ["cardiac", "emergency"],
        "highlights": ["Comprehensive Coronary Care Unit (CCU)", "Extracorporeal Membrane Oxygenation (ECMO)", "Dedicated Chest Pain Unit"]
    },
    {
        "id": "hosp-delhi-3",
        "name": "Max Super Specialty Hospital (Saket)",
        "category": "Multi-Specialty & Dermatology Center",
        "city": "Delhi NCR",
        "lat": 28.5284,
        "lon": 77.2120,
        "address": "1, 2 Press Enclave Marg, Saket, New Delhi - 110017",
        "emergency_phone": "+91 11 2651 5050",
        "ambulance": "011 4055 4055",
        "icu_beds": 110,
        "rating": 4.7,
        "specialties": ["skin", "thyroid", "cardiac", "liver", "emergency", "multi-specialty"],
        "highlights": ["Advanced Dermatology & Allergy Wing", "Thyroid & Metabolic Center", "24/7 Stroke & Cardiac Unit"]
    },
    {
        "id": "hosp-delhi-4",
        "name": "AIIMS (All India Institute of Medical Sciences)",
        "category": "Apex Government Referral & Trauma Center",
        "city": "Delhi NCR",
        "lat": 28.5672,
        "lon": 77.2100,
        "address": "Sri Aurobindo Marg, Ansari Nagar, New Delhi - 110029",
        "emergency_phone": "+91 11 2658 8500",
        "ambulance": "102",
        "icu_beds": 250,
        "rating": 4.9,
        "specialties": ["cardiac", "skin", "thyroid", "emergency", "multi-specialty"],
        "highlights": ["National Trauma Center", "Comprehensive Sub-specialty OPDs", "State-of-the-Art Intensive Care"]
    },
    {
        "id": "hosp-mumbai-1",
        "name": "Asian Heart Institute (BKC)",
        "category": "Dedicated Cardiac Super-Specialty",
        "city": "Mumbai",
        "lat": 19.0657,
        "lon": 72.8688,
        "address": "G / N Block, Bandra Kurla Complex, Bandra (E), Mumbai - 400051",
        "emergency_phone": "+91 22 6698 6666",
        "ambulance": "126126",
        "icu_beds": 70,
        "rating": 4.9,
        "specialties": ["cardiac", "emergency"],
        "highlights": ["99.8% Bypass Surgery Success Rate", "Dedicated Acute MI Response Team", "Pediatric & Adult Cardiology"]
    },
    {
        "id": "hosp-mumbai-2",
        "name": "Kokilaben Dhirubhai Ambani Hospital",
        "category": "Multi-Specialty & Dermatology/Endocrine Care",
        "city": "Mumbai",
        "lat": 19.1314,
        "lon": 72.8252,
        "address": "Rao Saheb Achutrao Patwardhan Marg, Four Bungalows, Andheri West, Mumbai - 400053",
        "emergency_phone": "+91 22 4269 6969",
        "ambulance": "022 4269 9999",
        "icu_beds": 140,
        "rating": 4.8,
        "specialties": ["skin", "thyroid", "cardiac", "liver", "emergency", "multi-specialty"],
        "highlights": ["Centre for Dermatology & Cosmetic Sciences", "Advanced Diabetes & Thyroid Institute", "Full-time Specialist System"]
    },
    {
        "id": "hosp-bangalore-1",
        "name": "Narayana Institute of Cardiac Sciences",
        "category": "World-Class Heart Center",
        "city": "Bangalore",
        "lat": 12.8222,
        "lon": 77.6896,
        "address": "258/A, Bommasandra Industrial Area, Anekal Taluk, Bangalore - 560099",
        "emergency_phone": "+91 80 7122 2222",
        "ambulance": "080 7122 2999",
        "icu_beds": 180,
        "rating": 4.8,
        "specialties": ["cardiac", "emergency"],
        "highlights": ["One of World's Largest Heart Hospitals", "Comprehensive Heart Failure Clinic", "24/7 Emergency Cath Labs"]
    },
    {
        "id": "hosp-bangalore-2",
        "name": "Manipal Hospital (Old Airport Road)",
        "category": "Multi-Specialty & Endocrine Wing",
        "city": "Bangalore",
        "lat": 12.9587,
        "lon": 77.6493,
        "address": "98, HAL Old Airport Rd, Kodihalli, Bengaluru - 560017",
        "emergency_phone": "+91 80 2502 4444",
        "ambulance": "080 2502 3333",
        "icu_beds": 105,
        "rating": 4.7,
        "specialties": ["thyroid", "skin", "cardiac", "liver", "emergency", "multi-specialty"],
        "highlights": ["Thyroid Nodule & Radio-Iodine Center", "Dermatology Clinic", "Cardiac Care Unit"]
    },
    {
        "id": "hosp-hyderabad-1",
        "name": "KIMS Hospitals (Secunderabad)",
        "category": "Multi-Specialty & Heart / Skin Care",
        "city": "Hyderabad",
        "lat": 17.4375,
        "lon": 78.4883,
        "address": "1-8-31/1, Minister Road, Krishna Nagar Colony, Begumpet, Secunderabad - 500003",
        "emergency_phone": "+91 40 4488 5000",
        "ambulance": "040 4488 5100",
        "icu_beds": 120,
        "rating": 4.8,
        "specialties": ["cardiac", "skin", "thyroid", "emergency", "multi-specialty"],
        "highlights": ["Comprehensive Heart & Lung Transplant Institute", "Endocrinology Center", "24/7 Trauma Wing"]
    },
    {
        "id": "hosp-kolkata-1",
        "name": "Medica Superspecialty Hospital",
        "category": "Cardio-Thoracic & Emergency Hospital",
        "city": "Kolkata",
        "lat": 22.4878,
        "lon": 83.9934,
        "address": "127, Mukundapur, E.M. Bypass, Kolkata - 700099",
        "emergency_phone": "+91 33 6652 0000",
        "ambulance": "033 6652 0100",
        "icu_beds": 90,
        "rating": 4.7,
        "specialties": ["cardiac", "skin", "emergency", "multi-specialty"],
        "highlights": ["Advanced Cardiac Intervention", "Critical Care & Dialysis Unit", "Emergency Burn & Skin Care"]
    }
]

def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Computes great-circle distance between two GPS coordinates in kilometers.
    """
    R = 6371.0  # Earth radius in kilometers
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2.0) ** 2 +
         math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
         math.sin(dlon / 2.0) ** 2)
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return round(R * c, 1)

def get_doctors_for_symptom(symptom_or_condition: str):
    """
    Matches relevant doctor profiles based on symptom or diagnosed condition.
    """
    q = (symptom_or_condition or "").lower()
    matched = []
    for doc in DOCTORS:
        # Check in handled symptoms or specialty or department
        if any(s in q for s in doc["symptoms_handled"]):
            matched.append(doc)
        elif doc["specialty"].lower() in q or doc["department"].lower() in q:
            matched.append(doc)
    
    # If no specific match, default to General Physician + top specialists
    if not matched:
        matched = [d for d in DOCTORS if d["specialty"] == "General Physician"] + DOCTORS[:2]
    return matched

def get_nearby_hospitals(user_lat=None, user_lon=None, city=None, specialty=None, limit=8):
    """
    Finds and ranks hospitals by distance, city, or specialty tag.
    """
    # Fallback coordinates if user location not provided
    if user_lat is None or user_lon is None:
        if city and city in CITY_COORDINATES:
            user_lat, user_lon = CITY_COORDINATES[city]
        else:
            user_lat, user_lon = CITY_COORDINATES["Delhi NCR"]

    filtered = []
    for h in HOSPITALS:
        if specialty and specialty.lower() not in [s.lower() for s in h["specialties"]]:
            continue
        if city and city.lower() != "all" and h["city"].lower() != city.lower():
            continue
        
        dist = haversine_distance(user_lat, user_lon, h["lat"], h["lon"])
        h_copy = dict(h)
        h_copy["distance_km"] = dist
        # Google Maps navigation URL
        h_copy["maps_url"] = f"https://www.google.com/maps/search/?api=1&query={h['lat']},{h['lon']}+({h['name'].replace(' ', '+')})"
        filtered.append(h_copy)

    filtered.sort(key=lambda x: x["distance_km"])
    return filtered[:limit]
