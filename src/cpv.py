"""CPV division names (2-digit), for plain-language output."""
DIVISIONS = {
    "03": "Agricultural & food raw products", "09": "Fuel & energy", "14": "Mining & minerals", "15": "Food & beverages",
    "16": "Agricultural machinery", "18": "Clothing & footwear", "19": "Leather & textiles", "22": "Printed matter",
    "24": "Chemicals", "30": "IT hardware & office machines", "31": "Electrical equipment & lighting",
    "32": "AV, radio & telecom equipment", "33": "Medical equipment & pharmaceuticals", "34": "Vehicles & transport equipment",
    "35": "Security, fire & defence equipment", "37": "Musical, sport & play equipment", "38": "Lab, measuring & optical equipment",
    "39": "Furniture, furnishings & appliances", "41": "Water", "42": "Industrial machinery", "43": "Mining & construction machinery",
    "44": "Construction materials", "45": "Construction works", "48": "Software", "50": "Repair & maintenance",
    "51": "Installation services", "55": "Hotel, restaurant & catering", "60": "Transport services", "63": "Logistics & travel",
    "64": "Postal & telecom services", "65": "Utilities", "66": "Financial & insurance", "70": "Real estate",
    "71": "Architecture, engineering & design", "72": "IT services", "73": "R&D services", "75": "Public administration",
    "76": "Oil & gas services", "77": "Agriculture, forestry & gardening services", "79": "Business services & consulting",
    "80": "Education & training", "85": "Health & social services", "90": "Cleaning, waste & environment",
    "92": "Recreation, culture & sport", "98": "Other community services",
}


def name(c2: str) -> str:
    return f"{c2} {DIVISIONS.get(str(c2), 'CPV ' + str(c2))}"
