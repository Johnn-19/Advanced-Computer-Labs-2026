"""Exact status and home-country mappings from the Milestone 1 notebook."""

NATIONALITY_TO_COUNTRIES = {
    "American": ["USA"], "American-Italian": ["USA", "Italy"], "Argentine": ["Argentina"],
    "Argentine-Italian": ["Argentina", "Italy"], "Australian": ["Australia"], "Austrian": ["Austria"],
    "Belgian": ["Belgium"], "Brazilian": ["Brazil"], "British": ["UK"], "Canadian": ["Canada"],
    "Chilean": ["Chile"], "Chinese": ["China"], "Colombian": ["Colombia"], "Czech": ["Czech Republic"],
    "Danish": ["Denmark"], "Dutch": ["Netherlands"], "East German": ["Germany"], "Finnish": ["Finland"],
    "French": ["France"], "German": ["Germany"], "Hungarian": ["Hungary"], "Indian": ["India"],
    "Indonesian": ["Indonesia"], "Irish": ["Ireland"], "Italian": ["Italy"], "Japanese": ["Japan"],
    "Liechtensteiner": ["Liechtenstein"], "Malaysian": ["Malaysia"], "Mexican": ["Mexico"],
    "Monegasque": ["Monaco"], "New Zealander": ["New Zealand"], "Polish": ["Poland"],
    "Portuguese": ["Portugal"], "Rhodesian": ["Rhodesia"], "Russian": ["Russia"],
    "South African": ["South Africa"], "Spanish": ["Spain"], "Swedish": ["Sweden"], "Swiss": ["Switzerland"],
    "Thai": ["Thailand"], "Uruguayan": ["Uruguay"], "Venezuelan": ["Venezuela"],
}

COUNTRY_ALIASES = {"United States": "USA"}

STATUS_CATEGORIES = {
    "mechanical": [
        "Engine", "Gearbox", "Transmission", "Clutch", "Hydraulics", "Electrical", "Radiator", "Suspension",
        "Brakes", "Differential", "Overheating", "Mechanical", "Driver Seat", "Driveshaft", "Fuel pressure",
        "Water pressure", "Throttle", "Steering", "Technical", "Electronics", "Heat shield fire", "Exhaust",
        "Oil leak", "Water leak", "Fuel pump", "Track rod", "Oil pressure", "Engine fire", "Engine misfire",
        "Pneumatics", "Wheel bearing", "Fuel system", "Oil line", "Launch control", "Fuel", "Power loss",
        "Drivetrain", "Ignition", "Chassis", "Battery", "Halfshaft", "Crankshaft", "Alternator", "Oil pump",
        "Fuel leak", "Injection", "Distributor", "Turbo", "CV joint", "Water pump", "Spark plugs", "Fuel pipe",
        "Oil pipe", "Axle", "Water pipe", "Magneto", "Supercharger", "Power Unit", "ERS", "Brake duct", "Seat",
        "Undertray", "Cooling system",
    ],
    "accident / driver": ["Accident", "Collision", "Spun off", "Fatal accident", "Collision damage", "Damage", "Debris"],
    "ambiguous": ["Retired", "Tyre", "Puncture", "Tyre puncture", "Wheel", "Wheel rim", "Wheel nut", "Front wing",
                  "Rear wing", "Broken wing", "Vibrations", "Stalled", "Handling", "Fire", "Safety belt", "Not restarted"],
    "driver health": ["Physical", "Injured", "Injury", "Eye injury", "Driver unwell", "Illness"],
    "regulation / withdrawal": ["Disqualified", "Excluded", "Withdrew", "Underweight", "107% Rule", "Did not qualify",
                                "Did not prequalify", "Safety", "Safety concerns"],
    "other (not a component failure)": ["Not classified", "Refuelling", "Fuel rig", "Out of fuel"],
}
