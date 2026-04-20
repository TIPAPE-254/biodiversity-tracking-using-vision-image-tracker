"""
Wildlife Biodiversity Information Database
Contains ecological metadata for species including IUCN status,
ecological roles, functional groups, and conservation information.
"""

animal_info = {
    # African Buffalo
    "buffalo": {
        "scientific_name": "Syncerus caffer",
        "iucn_status": "NT",  # Near Threatened
        "iucn_code": "NT",
        "ecological_role": "grazer",
        "functional_group": "herbivore",
        "kenya_parks": ["Masai Mara", "Tsavo", "Aberdare", "Nakuru"],
        "population_trend": "stable",
        "habitat": "Savannas, grasslands, and woodlands",
        "diet": "Grassland grazer",
        "conservation_priority": "medium"
    },
    
    # Thomson's Gazelle
    "gazelle": {
        "scientific_name": "Eudorcas thomsonii",
        "iucn_status": "LC",  # Least Concern
        "iucn_code": "LC",
        "ecological_role": "grazer",
        "functional_group": "herbivore",
        "kenya_parks": ["Masai Mara", "Nakuru", "Amboseli", "Tsavo"],
        "population_trend": "stable",
        "habitat": "Open grasslands and savannas",
        "diet": "Selective grazer",
        "conservation_priority": "low"
    },
    
    # Blue Wildebeest
    "wildebeest": {
        "scientific_name": "Connochaetes taurinus",
        "iucn_status": "LC",  # Least Concern
        "iucn_code": "LC",
        "ecological_role": "grazer",
        "functional_group": "herbivore",
        "kenya_parks": ["Masai Mara", "Serengeti", "Nakuru"],
        "population_trend": "stable",
        "habitat": "Open savannas and woodlands",
        "diet": "Bulk grazer",
        "conservation_priority": "low"
    },
    
    # Plains Zebra
    "zebra": {
        "scientific_name": "Equus quagga",
        "iucn_status": "NT",  # Near Threatened
        "iucn_code": "NT",
        "ecological_role": "grazer",
        "functional_group": "herbivore",
        "kenya_parks": ["Masai Mara", "Tsavo", "Nakuru", "Amboseli", "Serengeti"],
        "population_trend": "stable",
        "habitat": "Grasslands and savanna ecosystems",
        "diet": "Rough grazer",
        "conservation_priority": "medium"
    },
    
    # African Lion
    "lion": {
        "scientific_name": "Panthera leo",
        "iucn_status": "VU",  # Vulnerable
        "iucn_code": "VU",
        "ecological_role": "apex_predator",
        "functional_group": "carnivore",
        "kenya_parks": ["Masai Mara", "Tsavo", "Aberdare", "Nairobi"],
        "population_trend": "decreasing",
        "habitat": "Savannas, grasslands, and open woodlands",
        "diet": "Carnivore - large mammals",
        "conservation_priority": "high"
    },
    
    # Black Rhinoceros
    "rhino": {
        "scientific_name": "Diceros bicornis",
        "iucn_status": "CR",  # Critically Endangered
        "iucn_code": "CR",
        "ecological_role": "browser",
        "functional_group": "herbivore",
        "kenya_parks": ["Nairobi", "Tsavo", "Lake Nakuru"],
        "population_trend": "decreasing",
        "habitat": "Savannas, grasslands, and tropical bushland",
        "diet": "Browser - woody plants",
        "conservation_priority": "critical"
    },
    
    # African Elephant
    "elephant": {
        "scientific_name": "Loxodonta africana",
        "iucn_status": "EN",  # Endangered
        "iucn_code": "EN",
        "ecological_role": "mega-herbivore",
        "functional_group": "herbivore",
        "kenya_parks": ["Tsavo", "Masai Mara", "Aberdare", " Amboseli"],
        "population_trend": "decreasing",
        "habitat": "Various - forests, savannas, deserts",
        "diet": "Browser - fruits, bark, leaves",
        "conservation_priority": "critical"
    },
    
    # Leopard
    "leopard": {
        "scientific_name": "Panthera pardus",
        "iucn_status": "VU",  # Vulnerable
        "iucn_code": "VU",
        "ecological_role": "apex_predator",
        "functional_group": "carnivore",
        "kenya_parks": ["Masai Mara", "Tsavo", "Aberdare", "Nairobi"],
        "population_trend": "decreasing",
        "habitat": "Rocky outcrops, savannas, rainforests",
        "diet": "Carnivore - medium mammals",
        "conservation_priority": "high"
    },
    
    # Cheetah
    "cheetah": {
        "scientific_name": "Acinonyx jubatus",
        "iucn_status": "VU",  # Vulnerable
        "iucn_code": "VU",
        "ecological_role": "apex_predator",
        "functional_group": "carnivore",
        "kenya_parks": ["Masai Mara", "Nakuru", "Tsavo", "Amboseli"],
        "population_trend": "decreasing",
        "habitat": "Open grasslands and savannas",
        "diet": "Carnivore - fast prey",
        "conservation_priority": "high"
    },
    
    # Giraffe
    "giraffe": {
        "scientific_name": "Giraffa camelopardalis",
        "iucn_status": "VU",  # Vulnerable
        "iucn_code": "VU",
        "ecological_role": "browser",
        "functional_group": "herbivore",
        "kenya_parks": ["Nairobi", "Tsavo", "Masai Mara", "Nakuru"],
        "population_trend": "stable",
        "habitat": "Savannas, woodlands, and open forests",
        "diet": "Browser - acacia leaves",
        "conservation_priority": "high"
    },
    
    # Hippopotamus
    "hippo": {
        "scientific_name": "Hippopotamus amphibius",
        "iucn_status": "VU",  # Vulnerable
        "iucn_code": "VU",
        "ecological_role": "grazer",
        "functional_group": "herbivore",
        "kenya_parks": ["Masai Mara", "Nakuru", "Tsavo", "Aberdare"],
        "population_trend": "decreasing",
        "habitat": "Rivers, lakes, and swamps",
        "diet": "Grass grazer (night)",
        "conservation_priority": "high"
    },
    
    # Warthog
    "warthog": {
        "scientific_name": "Phacochoerus africanus",
        "iucn_status": "LC",  # Least Concern
        "iucn_code": "LC",
        "ecological_role": "grazer",
        "functional_group": "herbivore",
        "kenya_parks": ["Masai Mara", "Nakuru", "Tsavo", "Amboseli"],
        "population_trend": "stable",
        "habitat": "Savannas and grasslands",
        "diet": "Grass and roots",
        "conservation_priority": "low"
    },
    
    # Impala
    "impala": {
        "scientific_name": "Aepyceros melampus",
        "iucn_status": "LC",  # Least Concern
        "iucn_code": "LC",
        "ecological_role": "grazer/browser",
        "functional_group": "herbivore",
        "kenya_parks": ["Masai Mara", "Nakuru", "Tsavo", "Aberdare"],
        "population_trend": "stable",
        "habitat": "Woodlands and savannas",
        "diet": "Mixed grazer and browser",
        "conservation_priority": "low"
    },
    
    # Topi
    "topi": {
        "scientific_name": "Damaliscus lunatus",
        "iucn_status": "LC",  # Least Concern
        "iucn_code": "LC",
        "ecological_role": "grazer",
        "functional_group": "herbivore",
        "kenya_parks": ["Masai Mara", "Nakuru", "Tsavo"],
        "population_trend": "stable",
        "habitat": "Savannas and floodplains",
        "diet": "Grass grazer",
        "conservation_priority": "low"
    },
    
    # Waterbuck
    "waterbuck": {
        "scientific_name": "Kobus ellipsiprymnus",
        "iucn_status": "LC",  # Least Concern
        "iucn_code": "LC",
        "ecological_role": "grazer",
        "functional_group": "herbivore",
        "kenya_parks": ["Masai Mara", "Nakuru", "Aberdare", "Tsavo"],
        "population_trend": "stable",
        "habitat": "Near water sources, grasslands",
        "diet": "Grass grazer",
        "conservation_priority": "low"
    },
    
    # Olive Baboon
    "baboon": {
        "scientific_name": "Papio anubis",
        "iucn_status": "LC",  # Least Concern
        "iucn_code": "LC",
        "ecological_role": "omnivore",
        "functional_group": "primate",
        "kenya_parks": ["Masai Mara", "Tsavo", "Aberdare", "Nairobi"],
        "population_trend": "stable",
        "habitat": "Savannas, woodlands, and forests",
        "diet": "Omnivore - fruits, seeds, insects",
        "conservation_priority": "low"
    },
    
    # Unknown species (for active learning)
    "unknown": {
        "scientific_name": "Unknown",
        "iucn_status": "Unknown",
        "iucn_code": "UNK",
        "ecological_role": "Unknown",
        "functional_group": "Unknown",
        "kenya_parks": [],
        "population_trend": "Unknown",
        "habitat": "Unknown",
        "diet": "Unknown",
        "conservation_priority": "unknown"
    }
}


def get_iucn_status(species_name):
    """
    Get IUCN conservation status for a species.
    
    Args:
        species_name: Name of the species (case-insensitive)
    
    Returns:
        Dictionary with status information
    """
    species_key = species_name.lower().strip()
    info = animal_info.get(species_key, animal_info["unknown"])
    
    return {
        "status": info.get("iucn_code", "UNK"),
        "status_name": info.get("iucn_status", "Unknown"),
        "scientific_name": info.get("scientific_name", "Unknown"),
        "conservation_priority": info.get("conservation_priority", "unknown"),
        "population_trend": info.get("population_trend", "Unknown")
    }


def get_conservation_alert(species_name):
    """
    Check if a species triggers a conservation alert.
    
    Args:
        species_name: Name of the species
    
    Returns:
        Alert message if threatened species detected, None otherwise
    """
    status_info = get_iucn_status(species_name)
    status = status_info.get("status", "UNK")
    
    # High priority alerts for critically endangered, endangered, or vulnerable
    if status in ["CR", "EN", "VU"]:
        priority_labels = {
            "CR": "CRITICAL - Critically Endangered",
            "EN": "HIGH PRIORITY - Endangered",
            "VU": "Conservation Alert - Vulnerable"
        }
        return f"{priority_labels.get(status, status)}: {status_info.get('scientific_name', species_name)} detected. Population trend: {status_info.get('population_trend', 'Unknown')}"
    
    return None


def get_all_species():
    """Return list of all known species."""
    return [s for s in animal_info.keys() if s != "unknown"]
