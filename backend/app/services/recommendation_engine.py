"""Rule-based agricultural disease recommendation engine grounded in university/ICAR extension guides."""

from __future__ import annotations

import json
from pathlib import Path

from backend.app.config import settings
from backend.app.services.recommendation_i18n import (
    MEDICAL_AGRI_DISCLAIMER_I18N,
    RECOMMENDATION_TRANSLATIONS,
)

MEDICAL_AGRI_DISCLAIMER = (
    "Advisory Disclaimer: These recommendations summarize general Integrated Pest Management (IPM) "
    "and cultural practices from public agricultural extension resources. Do not apply chemical pesticides "
    "or fungicides without consulting a qualified agronomist, plant pathologist, or local agricultural "
    "extension officer to confirm diagnosis and region-approved dosage."
)

RECOMMENDATION_KB: dict[str, dict] = {
    "Tomato___Spider_mites": {
        "crop": "Tomato",
        "disease": "Two-Spotted Spider Mite",
        "is_healthy": False,
        "description": (
            "Hot, dry-weather pest infestation by Tetranychus urticae feeding on the underside of tomato "
            "leaves, causing stippling, bronzing, and fine webbing."
        ),
        "symptoms": [
            "Fine yellow or silvery stippling dots on the upper leaf surface",
            "Fine silky webbing on leaf undersides and growing tips",
            "Bronzed, dry, curling leaves in severe hot spells",
        ],
        "possible_causes": [
            "Hot, dry, dusty field conditions favoring rapid mite reproduction",
            "Overuse of broad-spectrum pyrethroids killing natural predatory mites",
        ],
        "prevention_methods": [
            "Keep field borders dust-free and avoid water stress",
            "Conserve natural predatory mites (Phytoseiulus) and ladybird beetles",
        ],
        "cultural_controls": [
            "Wash leaf undersides gently with clean water sprays in small plots",
            "Remove heavily infested lower leaves cleanly away from the field",
        ],
        "ipm_recommendations": [
            "Inspect leaf undersides with a 10x hand lens twice weekly during dry heat",
            "Use neem oil or horticultural soap sprays where approved before webbing builds",
        ],
        "treatment_options": [
            "Consult an agricultural extension officer for selective acaricides/miticides registered for tomato if thresholds are exceeded",
        ],
        "suitable_practices": ["Consistent drip irrigation to avoid drought stress", "Avoid excessive dusty tillage near crop rows"],
        "sources": ["UC IPM — Tomato Spider Mites", "ICAR-IIVR Pest Management Guide"],
    },
    "Tomato___Yellow_Leaf_Curl_Virus": {
        "crop": "Tomato",
        "disease": "Yellow Leaf Curl Virus",
        "is_healthy": False,
        "description": (
            "A destructive begomovirus (TYLCV) transmitted persistently by whiteflies (Bemisia tabaci), "
            "causing upward leaf cupping, interveinal yellowing, and severe stunting."
        ),
        "symptoms": [
            "Upward cupping and curling of young leaflets with bright yellow leaf margins",
            "Severe stunting of shoot tips and bushy appearance",
            "Flower drop and drastic reduction in fruit set",
        ],
        "possible_causes": [
            "Transmission by sweetpotato whitefly (Bemisia tabaci) from infected weeds or older crops",
            "Transplanting unprotected seedlings raised in open nurseries",
        ],
        "prevention_methods": [
            "Grow tomato seedlings inside 40-mesh insect-proof net houses",
            "Plant TYLCV-resistant or tolerant tomato hybrids",
        ],
        "cultural_controls": [
            "Rogue out and bury symptomatic plants early to halt whitefly spread",
            "Use silver reflective plastic mulch to repel arriving whiteflies",
        ],
        "ipm_recommendations": [
            "Deploy yellow sticky traps (10-12 per acre) for early whitefly monitoring",
            "Control reservoir weeds around field bunds between seasons",
        ],
        "treatment_options": [
            "Viral infections cannot be cured chemically; focus on vector management guided by local extension specialists",
        ],
        "suitable_practices": ["Crop-free host break between solanaceous plantings", "Border barrier crops like maize/sorghum"],
        "sources": ["Cornell Vegetable MD — Tomato Yellow Leaf Curl", "ICAR-IIVR Viral Disease Advisory"],
    },
    "Corn___Gray_Leaf_Spot": {
        "crop": "Maize (Corn)",
        "disease": "Gray Leaf Spot",
        "is_healthy": False,
        "description": (
            "Fungal foliar disease caused by Cercospora zeae-maydis forming characteristic rectangular, "
            "vein-bounded tan-to-gray lesions on maize leaves."
        ),
        "symptoms": [
            "Long, narrow rectangular lesions sharply bounded by parallel leaf veins",
            "Lesions start tan/yellowish and turn ash-gray under humid conditions",
            "Coalescence causing premature blighting of upper canopy leaves",
        ],
        "possible_causes": [
            "Fungal residue surviving in surface corn stubble under continuous maize cropping",
            "Warm temperatures paired with extended fog, dew, or high humidity",
        ],
        "prevention_methods": [
            "Select maize hybrids with high Gray Leaf Spot resistance ratings",
            "Rotate out of maize for 1 to 2 seasons in high-residue fields",
        ],
        "cultural_controls": [
            "Manage infected surface stubble cleanly after harvest",
            "Avoid overly dense plant populations that trap canopy humidity",
        ],
        "ipm_recommendations": [
            "Scout leaves below the ear leaf prior to tasseling",
            "Assess upper-canopy progression during grain fill",
        ],
        "treatment_options": [
            "Consult a local agronomist regarding threshold-based foliar fungicides around tasseling/silking if severe",
        ],
        "suitable_practices": ["Balanced potassium and nitrogen fertility", "Crop rotation with legumes"],
        "sources": ["Purdue Extension — Gray Leaf Spot of Corn", "ICAR-IIMR Maize Pathology"],
    },
    "Apple___Cedar_apple_rust": {
        "crop": "Apple",
        "disease": "Cedar Apple Rust",
        "is_healthy": False,
        "description": (
            "Heteroecious fungal rust caused by Gymnosporangium juniperi-virginianae creating bright "
            "yellow-orange spots on apple foliage and fruit."
        ),
        "symptoms": [
            "Bright yellow-orange circular spots on upper leaf surfaces",
            "Tiny dark pycnia dots in lesion centers and tube-like projections on leaf undersides",
            "Premature defoliation in susceptible apple cultivars",
        ],
        "possible_causes": [
            "Spring basidiospores blown from galls on nearby Juniperus / eastern red cedar trees during rain",
        ],
        "prevention_methods": [
            "Plant rust-resistant apple cultivars",
            "Remove galls on nearby ornamental junipers/cedars within 300m where practical",
        ],
        "cultural_controls": [
            "Prune canopies for rapid morning drying after spring rains",
            "Inspect nearby juniper hosts in late winter before gelatinous spore horns swell",
        ],
        "ipm_recommendations": [
            "Time protective scouting from pink-bud through petal-fall spring rains",
        ],
        "treatment_options": [
            "Consult a local orchard extension officer on spring protectant schedules where cedar hosts cannot be removed",
        ],
        "suitable_practices": ["Orchard sanitation and open-center pruning"],
        "sources": ["Cornell Fruit Resources — Cedar Apple Rust", "PennState Extension — Apple Diseases"],
    },
    "Grape___Esca_Black_Measles": {
        "crop": "Grape",
        "disease": "Esca (Black Measles)",
        "is_healthy": False,
        "description": (
            "Complex grapevine trunk fungal disease causing distinctive tiger-stripe interveinal yellowing "
            "and reddish-brown scorching on leaves."
        ),
        "symptoms": [
            "Tiger-stripe interveinal chlorosis and necrosis between green primary leaf veins",
            "Dark purplish-brown spotting on berry skins (black measles)",
            "Sudden apoplexy/wilting of shoots in hot summer periods",
        ],
        "possible_causes": [
            "Wood-colonizing fungi entering through large dormant pruning wounds",
            "Heat and water stress triggering foliar toxin expression",
        ],
        "prevention_methods": [
            "Prune during dry weather and protect large pruning wounds with approved sealants/Trichoderma",
            "Avoid making large trunk cuts during wet winter periods",
        ],
        "cultural_controls": [
            "Remove and burn dead cordons or severely affected wood away from the vineyard",
            "Prevent drought stress during peak summer heat waves",
        ],
        "ipm_recommendations": [
            "Mark symptomatic vines in summer for targeted remedial trunk surgery or replacement",
        ],
        "treatment_options": [
            "Consult a viticulture specialist for trunk renewal (retraining a healthy sucker) or biological wound protection",
        ],
        "suitable_practices": ["Double-pruning sanitation and sterilized secateurs between vines"],
        "sources": ["UC IPM — Grapevine Esca (Measles)", "ICAR-NRC Grapes Advisory"],
    },
    "Grape___Leaf_blight": {
        "crop": "Grape",
        "disease": "Leaf Blight (Isariopsis)",
        "is_healthy": False,
        "description": (
            "Fungal disease caused by Pseudocercospora vitis producing dark brown irregular necrotic patches "
            "on mature grapevine foliage."
        ),
        "symptoms": [
            "Irregular dull dark-brown to reddish lesions on older lower leaves",
            "Dark velvety spore tufts on the underside of lesions in humid weather",
            "Premature leaf yellowing and drop late in the season",
        ],
        "possible_causes": [
            "Overwintered fungus in fallen vineyard leaves activated by warm summer humidity",
        ],
        "prevention_methods": [
            "Collect and compost or destroy fallen infected grape leaves after harvest",
            "Maintain open canopy trellising for strong airflow",
        ],
        "cultural_controls": [
            "Prune excess vegetative shoots shading the fruiting zone",
            "Use drip irrigation to keep foliage dry",
        ],
        "ipm_recommendations": [
            "Scout lower mature leaves during post-monsoon humidity",
        ],
        "treatment_options": [
            "Seek local viticulture guidance if premature defoliation threatens berry ripening",
        ],
        "suitable_practices": ["Balanced vineyard nutrition and dormant hygiene"],
        "sources": ["ICAR-NRC Grapes — Foliar Diseases"],
    },
    "Rice___Brown_Spot": {
        "crop": "Rice",
        "disease": "Brown Spot",
        "is_healthy": False,
        "description": (
            "Fungal disease caused by Bipolaris oryzae forming oval sesame-seed-like brown lesions, "
            "especially severe in nutrient-deficient or rainfed soils."
        ),
        "symptoms": [
            "Oval to circular dark brown spots with a light yellow halo resembling sesame seeds",
            "Spots coalescing across blades under potassium or silicon deficiency",
            "Discolored or poorly filled grains when panicles are affected",
        ],
        "possible_causes": [
            "Seed-borne inoculum and nutrient-poor (potassium/nitrogen/silicon deficient) soils",
            "Prolonged leaf wetness and drought stress in upland/rainfed paddy",
        ],
        "prevention_methods": [
            "Use certified disease-free seed and hot-water or biological seed treatment",
            "Correct potassium, silicon, and zinc soil deficiencies based on soil tests",
        ],
        "cultural_controls": [
            "Maintain uniform soil moisture and avoid mid-season drought stress",
            "Remove infected crop stubble and wild grass hosts",
        ],
        "ipm_recommendations": [
            "Monitor tillering and booting stages in low-fertility plots",
        ],
        "treatment_options": [
            "Consult ICAR-NRRI or local agriculture extension officer for balanced nutrient correction and approved control measures",
        ],
        "suitable_practices": ["Soil-test-based NPK + K2O + zinc fertilization"],
        "sources": ["IRRI Rice Knowledge Bank — Brown Spot", "ICAR-NRRI Advisory"],
    },
    "Rice___Bacterial_Leaf_Blight": {
        "crop": "Rice",
        "disease": "Bacterial Leaf Blight",
        "is_healthy": False,
        "description": (
            "Vascular bacterial disease caused by Xanthomonas oryzae pv. oryzae producing wavy yellow-white "
            "blighting streaks starting from leaf tips and margins."
        ),
        "symptoms": [
            "Water-soaked yellowish stripes along leaf margins with wavy edges advancing toward the base",
            "Milky bacterial ooze droplets on young lesions in humid mornings",
            "Leaves drying to pale straw-gray (kresek wilting in severe seedling infections)",
        ],
        "possible_causes": [
            "Heavy monsoon winds, leaf injury, high nitrogen doses, and flooded paddy splash",
        ],
        "prevention_methods": [
            "Grow bacterial-blight-resistant rice varieties (e.g., Xa-gene cultivars)",
            "Avoid clipping seedling leaf tips before transplanting",
        ],
        "cultural_controls": [
            "Drain standing water temporarily during active disease outbreaks",
            "Split nitrogen applications and avoid excess urea during monsoon storms",
        ],
        "ipm_recommendations": [
            "Scout field edges and low-lying waterlogged pockets after cyclones or heavy storms",
        ],
        "treatment_options": [
            "Do not apply unverified antibiotics; consult state agriculture extension officers for approved management",
        ],
        "suitable_practices": ["Clean bunds, balanced NPK + potash, and proper plant spacing"],
        "sources": ["IRRI — Bacterial Blight of Rice", "ICAR-NRRI Crop Protection"],
    },
    "Wheat___Brown_Rust": {
        "crop": "Wheat",
        "disease": "Brown (Leaf) Rust",
        "is_healthy": False,
        "description": (
            "Fungal rust caused by Puccinia triticina forming scattered round orange-brown uredinial "
            "pustules mainly on the upper surface of wheat leaves."
        ),
        "symptoms": [
            "Small, round orange-brown dusty pustules scattered irregularly across leaf blades (not in stripes)",
            "Yellowing around dense pustule clusters leading to early flag-leaf senescence",
        ],
        "possible_causes": [
            "Wind-borne spores under moderate temperatures (15-25°C) with overnight dew",
        ],
        "prevention_methods": [
            "Cultivate brown-rust-resistant wheat varieties recommended for your agro-climatic zone",
            "Avoid late sowing which exposes grain-fill to warmer rust buildup",
        ],
        "cultural_controls": [
            "Destroy volunteer wheat seedlings over the off-season",
            "Maintain balanced nitrogen and phosphorus levels",
        ],
        "ipm_recommendations": [
            "Scout flag leaves weekly from booting through milk stage",
        ],
        "treatment_options": [
            "Consult local IIWBR / agriculture extension officers for threshold-based rust advisories",
        ],
        "suitable_practices": ["Varietal mosaic diversification across neighboring plots"],
        "sources": ["ICAR-IIWBR — Wheat Leaf (Brown) Rust"],
    },
    "Cotton___Leaf_Curl_Virus": {
        "crop": "Cotton",
        "disease": "Leaf Curl Virus",
        "is_healthy": False,
        "description": (
            "Begomovirus disease (CLCuV) vectored by whiteflies (Bemisia tabaci), causing upward/downward "
            "leaf curling, thickened dark veins, and cup-like leaf enations."
        ),
        "symptoms": [
            "Upward or downward curling of young cotton leaves with crinkled margins",
            "Pronounced thickening and darkening of leaf veins on the underside (vein swelling)",
            "Cup-shaped leafy outgrowths (enations) on the underside of major veins",
        ],
        "possible_causes": [
            "Whitefly transmission from infected weeds, ratoon cotton, or early-sown fields",
        ],
        "prevention_methods": [
            "Sow CLCuV-tolerant cotton hybrids at the recommended window",
            "Eradicate off-season weeds (Sida, Abutilon, wild okra) before sowing",
        ],
        "cultural_controls": [
            "Rogue early infected plants and avoid ratooning cotton stalks",
            "Avoid excessive nitrogen which attracts whiteflies",
        ],
        "ipm_recommendations": [
            "Monitor whitefly adults per leaf weekly using yellow sticky traps and neem-based sprays",
        ],
        "treatment_options": [
            "No chemical cures the virus itself; follow ICAR-CICR ETL whitefly IPM guidance with extension officers",
        ],
        "suitable_practices": ["Synchronous community-level sowing and clean field borders"],
        "sources": ["ICAR-CICR — Cotton Leaf Curl Virus Management"],
    },
    "Mango___Anthracnose": {
        "crop": "Mango",
        "disease": "Anthracnose",
        "is_healthy": False,
        "description": (
            "Fungal disease caused by Colletotrichum gloeosporioides producing dark sunken necrotic spots "
            "on young mango leaves, panicles, and fruit."
        ),
        "symptoms": [
            "Irregular dark brown to black necrotic spots on young tender leaves, often near tips and margins",
            "Shot-hole tearing as dried necrotic centers fall out",
            "Blossom blight and black sunken spots on ripening fruit",
        ],
        "possible_causes": [
            "High humidity, heavy dew, or unseasonal rain during new leaf flush and flowering",
        ],
        "prevention_methods": [
            "Prune dead twigs, overlapping branches, and mummified panicles after harvest",
            "Promote sunlight penetration and airflow inside the orchard canopy",
        ],
        "cultural_controls": [
            "Collect and destroy fallen blighted leaves and twigs beneath trees",
            "Avoid overhead canopy wetting during flush emergence",
        ],
        "ipm_recommendations": [
            "Inspect tender reddish-green leaf flushes and flower panicles weekly in humid weather",
        ],
        "treatment_options": [
            "Consult ICAR-CISH or state horticulture officers for approved pre-bloom and post-rain orchard protection",
        ],
        "suitable_practices": ["Post-harvest canopy pruning and balanced micronutrients"],
        "sources": ["ICAR-Central Institute for Subtropical Horticulture (CISH) — Mango Anthracnose"],
    },
    "Mango___Powdery_Mildew": {
        "crop": "Mango",
        "disease": "Powdery Mildew",
        "is_healthy": False,
        "description": (
            "Fungal disease caused by Oidium mangiferae forming powdery white-gray superficial growth on "
            "mango leaves, shoots, and flowering panicles."
        ),
        "symptoms": [
            "White powdery fungal patches on upper and lower surfaces of young mango leaves and flower stalks",
            "Curling, distortion, and browning of affected tender leaves",
            "Heavy premature drop of infected flowers and pea-sized fruitlets",
        ],
        "possible_causes": [
            "Cool mornings, high relative humidity, and cloudy weather during flowering/flush stages",
        ],
        "prevention_methods": [
            "Prune crowded inner branches after harvest to improve orchard ventilation",
            "Monitor weather forecasts during panicle emergence",
        ],
        "cultural_controls": [
            "Remove severely mildewed panicles and shoots early before spore clouds spread",
        ],
        "ipm_recommendations": [
            "Begin weekly scouting as soon as panicles emerge until marble-stage fruit set",
        ],
        "treatment_options": [
            "Consult a local horticulture extension specialist for approved sulfur or systemic orchard options when panicles are threatened",
        ],
        "suitable_practices": ["Open canopy architecture and timely winter irrigation management"],
        "sources": ["ICAR-CISH — Mango Powdery Mildew"],
    },
    "Mango___healthy": {
        "crop": "Mango",
        "disease": "Healthy",
        "is_healthy": True,
        "description": "Mango foliage is clean, glossy green, and free from anthracnose lesions or powdery mildew.",
        "symptoms": ["Firm, uniform green leaves without tip scorching or white powder"],
        "possible_causes": ["Well-ventilated orchard canopy and timely pruning"],
        "prevention_methods": ["Continue annual post-harvest pruning and orchard floor hygiene"],
        "cultural_controls": ["Balanced organic manure + NPK + boron/zinc foliar care as per soil test"],
        "ipm_recommendations": ["Monitor mango hoppers and powdery mildew during panicle emergence"],
        "treatment_options": ["No treatment required."],
        "suitable_practices": ["Basin mulching and drip irrigation during fruit development"],
        "sources": ["ICAR-CISH Mango Production Guidelines"],
    },
    "Tomato___Bacterial_spot": {
        "crop": "Tomato",
        "disease": "Bacterial Spot",
        "is_healthy": False,
        "description": (
            "A warm-weather bacterial disease caused by Xanthomonas species affecting tomato foliage, "
            "stems, and fruit, often spread rapidly by rain splash and overhead irrigation."
        ),
        "symptoms": [
            "Small, dark, water-soaked circular spots on leaves that turn brown to black",
            "Yellow halos surrounding older leaf lesions",
            "Shot-hole appearance or premature yellowing and defoliation in severe outbreaks",
        ],
        "possible_causes": [
            "Contaminated seed or infected transplant seedlings",
            "Warm, humid weather with frequent rainfall or overhead sprinkler irrigation",
            "Mechanical spread by tools, hands, or wind-driven rain splash",
        ],
        "prevention_methods": [
            "Start with certified disease-free or hot-water-treated seeds and healthy transplants",
            "Rotate out of solanaceous crops (tomato, pepper, potato) for at least 2 to 3 years",
            "Sanitize pruning shears, stakes, and trays between crop cycles",
        ],
        "cultural_controls": [
            "Switch from overhead watering to drip or furrow irrigation to keep foliage dry",
            "Avoid working in fields when leaves are wet from dew or rain",
            "Remove and destroy heavily infected lower leaves and post-harvest crop debris",
        ],
        "ipm_recommendations": [
            "Scout seedlings weekly before transplanting and cull symptomatic plants early",
            "Use plastic or organic mulch to minimize soil splash onto lower leaves",
            "Combine resistant/tolerant cultivars with strict sanitation",
        ],
        "treatment_options": [
            "Isolate or prune heavily affected foliage carefully during dry weather",
            "Consult a local agricultural extension officer regarding approved copper-based or biological bactericides registered in your region",
            "Never apply unverified chemical mixtures; follow local label regulations and pre-harvest intervals",
        ],
        "suitable_practices": [
            "Maintain wide plant spacing for airflow",
            "Stake and prune tomatoes to keep canopy off the soil",
        ],
        "sources": [
            "Cornell Vegetable MD Online — Tomato Bacterial Spot",
            "ICAR-IIVR Good Agricultural Practices for Tomato",
        ],
    },
    "Tomato___Early_blight": {
        "crop": "Tomato",
        "disease": "Early Blight",
        "is_healthy": False,
        "description": (
            "A common fungal disease caused by Alternaria solani / Alternaria linariae producing "
            "characteristic concentric-ring target spots on older tomato foliage."
        ),
        "symptoms": [
            "Dark brown to black circular lesions with concentric target-like rings on older lower leaves",
            "Surrounding bright yellow chlorotic halo around spots",
            "Progressive upward defoliation exposing fruit to sunscald",
        ],
        "possible_causes": [
            "Overwintering fungal spores in crop residue or solanaceous weeds",
            "Warm temperatures paired with prolonged leaf wetness or high humidity",
            "Plant nutrient stress, particularly nitrogen or potassium deficiency",
        ],
        "prevention_methods": [
            "Practice a 2 to 3 year crop rotation away from tomato, potato, and eggplant",
            "Use clean mulch around plant bases to block soil-borne spore splash",
            "Select cultivars with tolerance to Alternaria leaf blight",
        ],
        "cultural_controls": [
            "Prune lower leaves up to the first fruit cluster once plants are established",
            "Water at the soil line early in the day so foliage dries rapidly",
            "Maintain balanced soil fertility and remove volunteer solanaceous weeds",
        ],
        "ipm_recommendations": [
            "Monitor lower canopy after flowering and fruit set when susceptibility increases",
            "Remove infected crop residue promptly after harvest rather than tilling it shallowly",
            "Combine biologicals (e.g., Trichoderma soil amendments where locally recommended) with cultural hygiene",
        ],
        "treatment_options": [
            "Remove severely spotted lower leaves and dispose of them away from the field",
            "Seek guidance from a certified agronomist on locally approved protectant fungicides if disease progresses rapidly",
        ],
        "suitable_practices": [
            "Trellising and adequate row spacing for rapid canopy drying",
            "Balanced NPK + calcium nutrition based on soil testing",
        ],
        "sources": [
            "University of Minnesota Extension — Early Blight in Tomato",
            "ICAR Crop Protection Guidelines — Solanaceous Vegetables",
        ],
    },
    "Tomato___Late_blight": {
        "crop": "Tomato",
        "disease": "Late Blight",
        "is_healthy": False,
        "description": (
            "A destructive oomycete disease caused by Phytophthora infestans capable of collapsing "
            "entire tomato and potato canopies rapidly under cool, wet conditions."
        ),
        "symptoms": [
            "Large, irregular water-soaked pale-green to dark-brown blotches on leaves",
            "White cottony or powdery sporangial growth on leaf undersides during humid mornings",
            "Rapid browning and shriveling of stems and firm dark lesions on fruit",
        ],
        "possible_causes": [
            "Wind-blown sporangia from nearby infected tomato or potato fields or cull piles",
            "Cool, overcast, rainy or foggy weather with prolonged high relative humidity",
            "Infected transplants or volunteer potato tubers",
        ],
        "prevention_methods": [
            "Destroy cull piles and volunteer potato/tomato plants before planting season",
            "Plant certified disease-free seed tubers and transplants; choose late-blight-resistant varieties",
            "Avoid planting tomatoes immediately adjacent to early-season potatoes",
        ],
        "cultural_controls": [
            "Ensure excellent air circulation through pruning, staking, and wider spacing",
            "Irrigate strictly at root zone in the morning; avoid evening or overhead watering",
            "Promptly bag and remove isolated infected plants to slow epidemic spread",
        ],
        "ipm_recommendations": [
            "Follow regional late blight forecasting alerts during cool wet periods",
            "Inspect leaf undersides twice weekly during humid weather",
            "Coordinate neighborhood-level sanitation of volunteer hosts",
        ],
        "treatment_options": [
            "Because late blight spreads aggressively, immediately consult your local agricultural extension service or plant clinic",
            "An agronomist can advise on approved oomycete-targeted protectant or systemic interventions appropriate for your growth stage",
        ],
        "suitable_practices": [
            "Rain-shelter or protected cultivation in high-rainfall zones",
            "Strict sanitation of tools and boots after inspecting infected blocks",
        ],
        "sources": [
            "USAblight / Cornell Late Blight Management Guide",
            "ICAR-CPRI & IIVR Late Blight Advisory",
        ],
    },
    "Tomato___Leaf_Mold": {
        "crop": "Tomato",
        "disease": "Leaf Mold",
        "is_healthy": False,
        "description": (
            "A fungal disease caused by Passalora fulva (formerly Fulvia fulva), prevalent in "
            "high-humidity greenhouses, polyhouses, and dense field canopies."
        ),
        "symptoms": [
            "Pale greenish-yellow spots on the upper leaf surface with indistinct margins",
            "Olive-green to grayish-purple velvety mold growth directly beneath spots on the lower leaf surface",
            "Curling, withering, and premature drop of older leaves",
        ],
        "possible_causes": [
            "Relative humidity exceeding 85% with poor ventilation",
            "Overcrowded greenhouse or polyhouse plantings",
            "Surviving fungal conidia on greenhouse structures and crop debris",
        ],
        "prevention_methods": [
            "Grow tomato hybrids carrying genetic resistance (Cf genes) for protected cultivation",
            "Disinfect greenhouse benches, trellises, and structural surfaces between crops",
            "Use clean disease-free seed",
        ],
        "cultural_controls": [
            "Increase ventilation, exhaust airflow, and plant spacing to keep relative humidity below 80%",
            "Avoid wetting foliage; water early in the day using drip irrigation",
            "Prune excess suckers and lower leaves to open the canopy",
        ],
        "ipm_recommendations": [
            "Monitor humidity sensors inside polyhouses especially during night cooling",
            "Remove first symptomatic leaves carefully into sealed bags to prevent airborne spore dispersal",
        ],
        "treatment_options": [
            "Prioritize humidity reduction and airflow management immediately",
            "Consult an extension specialist for greenhouse-approved biological or fungicidal options if cultural controls are insufficient",
        ],
        "suitable_practices": [
            "Side-ventilation and horizontal airflow fans in polyhouses",
            "3-year rotation where soil-grown in tunnels",
        ],
        "sources": [
            "Clemson Cooperative Extension — Tomato Leaf Mold",
            "TNAU Agritech Portal — Protected Cultivation Tomato Diseases",
        ],
    },
    "Tomato___Septoria_leaf_spot": {
        "crop": "Tomato",
        "disease": "Septoria Leaf Spot",
        "is_healthy": False,
        "description": (
            "A fungal foliar disease caused by Septoria lycopersici that begins on lower leaves "
            "after fruit set and causes progressive upward defoliation."
        ),
        "symptoms": [
            "Numerous small circular spots (2–5 mm) with dark brown borders and tan or gray centers",
            "Tiny black dot-like fruiting bodies (pycnidia) visible in the center of mature spots",
            "Affected leaves turn yellow, wither, and drop from the bottom up",
        ],
        "possible_causes": [
            "Fungal survival on overwintered tomato debris and solanaceous weeds (e.g., horsenettle, nightshade)",
            "Warm wet weather and splashing rain or irrigation water",
        ],
        "prevention_methods": [
            "Rotate out of tomatoes and related weeds for at least 2 to 3 years",
            "Apply straw, leaf, or plastic mulch right after transplanting",
            "Remove and destroy crop debris completely at season end",
        ],
        "cultural_controls": [
            "Stake plants and prune bottom leaves touching or near the soil",
            "Avoid overhead watering and avoid handling wet plants",
            "Control solanaceous weeds around field borders",
        ],
        "ipm_recommendations": [
            "Inspect lower leaves weekly once plants reach flowering",
            "Maintain vigorous plants via balanced fertilization without excessive lush nitrogen",
        ],
        "treatment_options": [
            "Remove lower symptomatic leaves promptly when lesions first appear",
            "Consult a local agricultural extension officer regarding approved protectant fungicide schedules if wet weather persists",
        ],
        "suitable_practices": [
            "Drip irrigation + mulching",
            "Clean tool sanitation between rows",
        ],
        "sources": [
            "Cornell Vegetable MD Online — Septoria Leaf Spot of Tomato",
            "PennState Extension — Tomato Diseases",
        ],
    },
    "Tomato___healthy": {
        "crop": "Tomato",
        "disease": "Healthy",
        "is_healthy": True,
        "description": "No visible foliar disease symptoms detected; leaf tissue appears healthy.",
        "symptoms": ["Uniform green chlorophyll coloration without necrotic spots or halos"],
        "possible_causes": ["Normal healthy crop growth under favorable management"],
        "prevention_methods": [
            "Continue weekly field scouting of upper and lower leaf surfaces",
            "Maintain crop rotation and weed-free field borders",
        ],
        "cultural_controls": [
            "Use morning drip irrigation to keep foliage dry",
            "Maintain balanced soil moisture and nutrition",
        ],
        "ipm_recommendations": [
            "Monitor yellow sticky traps and weather humidity forecasts proactively",
            "Preserve beneficial predatory insects by avoiding unnecessary broad-spectrum sprays",
        ],
        "treatment_options": ["No disease treatment needed at this time."],
        "suitable_practices": [
            "Mulching, staking, and periodic soil nutrient testing",
        ],
        "sources": [
            "ICAR-IIVR Tomato Cultivation Best Practices",
        ],
    },
    "Potato___Early_blight": {
        "crop": "Potato",
        "disease": "Early Blight",
        "is_healthy": False,
        "description": (
            "Foliar disease caused by Alternaria solani that typically affects maturing potato plants "
            "or crops under nutrient/moisture stress."
        ),
        "symptoms": [
            "Small dark brown spots enlarging into circular/angular lesions with concentric rings",
            "Lesions often bounded by major leaf veins",
            "Yellowing and premature senescence of lower canopy",
        ],
        "possible_causes": [
            "Spores surviving in infected potato vines and soil debris",
            "Alternating wet and dry periods, warm temperatures, and nitrogen/potassium stress",
        ],
        "prevention_methods": [
            "Plant certified disease-free seed tubers and tolerant varieties",
            "Maintain a 3-year crop rotation with non-host crops (cereals, legumes)",
        ],
        "cultural_controls": [
            "Ensure adequate nitrogen and potassium fertilization to sustain vine vigor",
            "Avoid overhead irrigation late in the afternoon",
            "Allow tuber skins to mature before harvest to avoid tuber infection",
        ],
        "ipm_recommendations": [
            "Scout lower leaves regularly starting around tuber initiation",
            "Destroy volunteer potatoes and infected haulms before harvest",
        ],
        "treatment_options": [
            "Address crop nutrient or irrigation stress first",
            "Consult a regional agronomist before selecting any locally approved protectant fungicide",
        ],
        "suitable_practices": [
            "Proper hilling/earthing-up to shield developing tubers",
            "Balanced fertilization schedule",
        ],
        "sources": [
            "ICAR-Central Potato Research Institute (CPRI) — Early Blight Advisory",
            "North Dakota State University Extension — Potato Early Blight",
        ],
    },
    "Potato___Late_blight": {
        "crop": "Potato",
        "disease": "Late Blight",
        "is_healthy": False,
        "description": (
            "Severe oomycete disease caused by Phytophthora infestans affecting potato leaves, stems, "
            "and tubers; capable of rapid epidemic spread in cool, moist weather."
        ),
        "symptoms": [
            "Irregular dark water-soaked lesions expanding rapidly across leaflets and petioles",
            "Pale green halos and white mildew-like spore growth on undersides in high humidity",
            "Distinctive foul odor in heavily blighted fields",
        ],
        "possible_causes": [
            "Infected seed tubers, volunteer plants, or cull piles",
            "Cool (12–22°C), humid, rainy or misty conditions",
        ],
        "prevention_methods": [
            "Use strictly certified blight-free seed tubers and resistant cultivars (e.g., regionally recommended varieties)",
            "Eliminate cull piles and volunteer potato sprouts early",
        ],
        "cultural_controls": [
            "Hill soil well over tubers to reduce sporangia washing onto tubers",
            "Kill or remove infected vines at least 2 weeks prior to harvest to protect tubers",
            "Avoid harvesting during wet conditions",
        ],
        "ipm_recommendations": [
            "Follow local late blight decision support/weather alerts",
            "Rogue out isolated early infection foci immediately",
        ],
        "treatment_options": [
            "Escalate immediately to a local agricultural extension specialist due to high epidemic risk",
            "Only apply extension-approved late-blight management products under professional guidance",
        ],
        "suitable_practices": [
            "Well-drained ridges and wide row spacing",
            "Post-harvest sorting before storage",
        ],
        "sources": [
            "ICAR-CPRI Late Blight Management Manual",
            "Cornell University — Late Blight of Potato",
        ],
    },
    "Potato___healthy": {
        "crop": "Potato",
        "disease": "Healthy",
        "is_healthy": True,
        "description": "Potato foliage shows healthy green structure with no characteristic blight lesions.",
        "symptoms": ["Intact healthy compound leaves without concentric spots or water-soaked blotches"],
        "possible_causes": ["Effective crop hygiene and favorable growing conditions"],
        "prevention_methods": [
            "Continue regular scouting especially during cool wet spells",
            "Keep ridges hilled and free of weeds",
        ],
        "cultural_controls": [
            "Maintain consistent soil moisture without waterlogging",
            "Practice 3-year crop rotation",
        ],
        "ipm_recommendations": [
            "Track regional pest and blight bulletins weekly",
        ],
        "treatment_options": ["No treatment required."],
        "suitable_practices": ["Balanced potash & phosphorus management for tuber quality"],
        "sources": ["ICAR-CPRI Good Agricultural Practices"],
    },
    "Pepper_bell___Bacterial_spot": {
        "crop": "Bell Pepper",
        "disease": "Bacterial Spot",
        "is_healthy": False,
        "description": (
            "Bacterial leaf and fruit spot caused by Xanthomonas spp., leading to leaf drop, "
            "reduced yield, and sunscald exposure on bell pepper."
        ),
        "symptoms": [
            "Small water-soaked lesions on lower leaf surfaces turning dark brown/black with a greasy appearance",
            "Raised scab-like spots on fruits and yellow halos on leaves",
            "Severe yellowing and premature shedding of leaves",
        ],
        "possible_causes": [
            "Seed-borne inoculum or contaminated nursery transplants",
            "Warm rainy weather, wind-driven splash, and overhead irrigation",
        ],
        "prevention_methods": [
            "Plant bacterial-spot-resistant bell pepper hybrids (Bs1–Bs5 resistance where available)",
            "Use certified pathogen-free seed and sanitized nursery trays",
            "Rotate away from peppers and tomatoes for 2–3 years",
        ],
        "cultural_controls": [
            "Use drip irrigation and plastic/organic mulch",
            "Avoid field entry when foliage is wet",
            "Control weeds and remove severely infected debris after harvest",
        ],
        "ipm_recommendations": [
            "Inspect nursery seedlings carefully before field transplanting",
            "Sanitize tools and stakes between plots",
        ],
        "treatment_options": [
            "Remove heavily affected leaves during dry weather",
            "Consult an agricultural extension specialist on locally approved copper/biological options",
        ],
        "suitable_practices": [
            "Well-drained raised beds and balanced nutrition",
        ],
        "sources": [
            "Clemson Cooperative Extension — Pepper Diseases",
            "TNAU Agritech Portal — Chilli & Capsicum Crop Protection",
        ],
    },
    "Pepper_bell___healthy": {
        "crop": "Bell Pepper",
        "disease": "Healthy",
        "is_healthy": True,
        "description": "Bell pepper leaf appears vibrant and free of bacterial spot lesions or chlorosis.",
        "symptoms": ["Smooth glossy green leaf lamina with no water-soaked or necrotic lesions"],
        "possible_causes": ["Healthy crop management and clean nursery stock"],
        "prevention_methods": [
            "Continue weekly foliage inspection and nursery hygiene",
            "Maintain crop rotation with non-solanaceous crops",
        ],
        "cultural_controls": [
            "Irrigate at root zone using drip lines",
            "Avoid excessive nitrogen which promotes overly tender foliage",
        ],
        "ipm_recommendations": [
            "Monitor for aphids, thrips, and whiteflies that can vector viruses",
        ],
        "treatment_options": ["No treatment required."],
        "suitable_practices": ["Mulched raised beds and balanced calcium/potassium feeding"],
        "sources": ["TNAU Agritech Portal — Capsicum Cultivation"],
    },
    "Corn___Common_rust": {
        "crop": "Maize (Corn)",
        "disease": "Common Rust",
        "is_healthy": False,
        "description": "Fungal foliar disease caused by Puccinia sorghi producing cinnamon-brown pustules on upper and lower maize leaf surfaces.",
        "symptoms": ["Elongated brick-red to cinnamon-brown pustules scattered on both leaf surfaces", "Pustules darken to black as teliospores mature"],
        "possible_causes": ["Wind-borne urediniospores arriving during cool, humid weather (16-23°C)"],
        "prevention_methods": ["Plant maize hybrids with polygenic resistance to Puccinia sorghi", "Avoid excessively late planting dates"],
        "cultural_controls": ["Balanced nitrogen/potash fertilization", "Remove volunteer maize plants"],
        "ipm_recommendations": ["Scout whorl and ear leaves prior to tasseling"],
        "treatment_options": ["Consult local extension specialist if rust exceeds economic threshold on seed/sweet corn before silking"],
        "suitable_practices": ["Optimal plant spacing for airflow"],
        "sources": ["ICAR-IIMR Maize Pathology Advisory", "Purdue Extension — Common Rust of Corn"],
    },
    "Corn___Northern_Leaf_Blight": {
        "crop": "Maize (Corn)",
        "disease": "Northern Leaf Blight",
        "is_healthy": False,
        "description": "Fungal blight caused by Exserohilum turcicum characterized by long cigar-shaped gray-green lesions.",
        "symptoms": ["Cigar-shaped elliptical gray-green to tan lesions (3-15 cm long)", "Lesions coalesce and blight entire leaves"],
        "possible_causes": ["Overwintering residue from previous maize crops and moderate temperatures with heavy dew"],
        "prevention_methods": ["Rotate maize with soybean or pulses for 1-2 years", "Use resistant hybrids (Ht genes / polygenic tolerance)"],
        "cultural_controls": ["Incorporate or manage infected crop residue post-harvest"],
        "ipm_recommendations": ["Monitor ear leaf and leaves immediately below ear leaf at silking"],
        "treatment_options": ["Consult a qualified agronomist regarding regionally approved fungicide timing if upper canopy is threatened during grain fill"],
        "suitable_practices": ["Balanced residue management and timely sowing"],
        "sources": ["ICAR-IIMR Maize Diseases", "Cornell Field Crops — Northern Corn Leaf Blight"],
    },
    "Corn___healthy": {
        "crop": "Maize (Corn)",
        "disease": "Healthy",
        "is_healthy": True,
        "description": "Maize foliage appears healthy without rust pustules or necrotic blight lesions.",
        "symptoms": ["Uniform dark green leaves with clean parallel venation"],
        "possible_causes": ["Good hybrid vigor and balanced nutrition"],
        "prevention_methods": ["Continue weekly scouting through silking"],
        "cultural_controls": ["Maintain adequate soil moisture during tasseling"],
        "ipm_recommendations": ["Monitor fall armyworm and foliar disease bulletins"],
        "treatment_options": ["No treatment required."],
        "suitable_practices": ["Split nitrogen application based on crop stage"],
        "sources": ["ICAR-IIMR Agronomy Guide"],
    },
    "Apple___Apple_scab": {
        "crop": "Apple",
        "disease": "Apple Scab",
        "is_healthy": False,
        "description": "Fungal disease caused by Venturia inaequalis affecting apple leaves and fruit, common in cool spring rains.",
        "symptoms": ["Olive-green to velvety dark spots on upper and lower leaf surfaces", "Puckering and premature leaf drop"],
        "possible_causes": ["Ascospores released from overwintered fallen apple leaves during spring wetting"],
        "prevention_methods": ["Plant scab-resistant cultivars", "Rake, shred, or compost fallen orchard leaves in autumn"],
        "cultural_controls": ["Prune trees to open canopy for rapid drying after rain"],
        "ipm_recommendations": ["Track spring Mills infection periods (leaf wetness + temperature)"],
        "treatment_options": ["Consult horticulture extension specialist on protectant scheduling during primary ascospore release"],
        "suitable_practices": ["Orchard floor sanitation and drip irrigation"],
        "sources": ["ICAR-CITH Temperate Horticulture Guide", "Cornell Fruit Resources — Apple Scab"],
    },
    "Apple___Black_rot": {
        "crop": "Apple",
        "disease": "Black Rot",
        "is_healthy": False,
        "description": "Fungal disease (Botryosphaeria obtusa) causing 'frogeye' leaf spots, fruit rot, and limb cankers.",
        "symptoms": ["Purple specks expanding into circular brown lesions with purple margins (frogeye leaf spot)"],
        "possible_causes": ["Mummified fruits and dead pruning wood harboring fungal spores"],
        "prevention_methods": ["Prune out dead wood, fire-blight strikes, and mummified fruit before bud break"],
        "cultural_controls": ["Burn or remove pruned cankers from orchard floor"],
        "ipm_recommendations": ["Inspect trees after hail or pruning wounds"],
        "treatment_options": ["Prioritize canker sanitation and consult an orchard specialist for approved protectant options"],
        "suitable_practices": ["Clean pruning cuts painted/sanitized per local orchard guidance"],
        "sources": ["PennState Extension — Apple Black Rot"],
    },
    "Apple___healthy": {
        "crop": "Apple",
        "disease": "Healthy",
        "is_healthy": True,
        "description": "Apple leaf appears free of scab or frogeye lesions.",
        "symptoms": ["Clean green serrated foliage"],
        "possible_causes": ["Effective orchard sanitation and pruning"],
        "prevention_methods": ["Continue autumn leaf sanitation"],
        "cultural_controls": ["Maintain open canopy pruning"],
        "ipm_recommendations": ["Monitor pheromone traps and spring rain events"],
        "treatment_options": ["No treatment required."],
        "suitable_practices": ["Balanced micro-nutrient (boron/zinc) orchard feeding"],
        "sources": ["ICAR-CITH Orchard Management"],
    },
    "Grape___Black_rot": {
        "crop": "Grape",
        "disease": "Black Rot",
        "is_healthy": False,
        "description": "Fungal disease caused by Guignardia bidwellii producing reddish-brown leaf lesions with tiny black pycnidia.",
        "symptoms": ["Tan circular spots with dark reddish-brown borders and black pinhead fruiting bodies"],
        "possible_causes": ["Overwintered berry mummies on vines or vineyard floor during warm wet weather"],
        "prevention_methods": ["Remove all mummified clusters during dormant pruning", "Select open-canopy training systems"],
        "cultural_controls": ["Leaf-pulling around fruit zone for airflow and sunlight penetration"],
        "ipm_recommendations": ["Focus protection from pre-bloom through 4-6 weeks post-bloom"],
        "treatment_options": ["Consult viticulture extension officer for locally approved black rot interventions"],
        "suitable_practices": ["Weed control under trellis and drip irrigation"],
        "sources": ["ICAR-NRC Grapes Advisory", "Ohio State Extension — Grape Black Rot"],
    },
    "Grape___healthy": {
        "crop": "Grape",
        "disease": "Healthy",
        "is_healthy": True,
        "description": "Grapevine leaf shows healthy structure without necrotic spots or powdery patches.",
        "symptoms": ["Uniform lobed green leaf lamina"],
        "possible_causes": ["Good trellis airflow and vineyard hygiene"],
        "prevention_methods": ["Continue canopy management and dormant mummy removal"],
        "cultural_controls": ["Drip irrigation and balanced potassium nutrition"],
        "ipm_recommendations": ["Monitor downy/powdery mildew weather indices"],
        "treatment_options": ["No treatment required."],
        "suitable_practices": ["Periodic petiole nutrient analysis"],
        "sources": ["ICAR-NRC Grapes"],
    },
    "Rice___Leaf_Blast": {
        "crop": "Rice",
        "disease": "Leaf Blast",
        "is_healthy": False,
        "description": "Fungal disease caused by Magnaporthe oryzae forming diamond/spindle-shaped lesions on rice leaves.",
        "symptoms": ["Spindle- or diamond-shaped lesions with gray/whitish centers and dark brown borders"],
        "possible_causes": ["Excessive nitrogen fertilization, prolonged dew/leaf wetness, and susceptible varieties"],
        "prevention_methods": ["Cultivate blast-resistant rice varieties", "Avoid excessive split nitrogen doses"],
        "cultural_controls": ["Maintain proper water depth (avoid drought stress in upland rice)", "Destroy infected stubbles"],
        "ipm_recommendations": ["Scout nurseries and tillering stage weekly"],
        "treatment_options": ["Consult state agriculture department or ICAR-NRRI specialist before applying any blast fungicide"],
        "suitable_practices": ["Silicon-enriched soil management and balanced NPK"],
        "sources": ["ICAR-National Rice Research Institute (NRRI) — Rice Blast"],
    },
    "Rice___healthy": {
        "crop": "Rice",
        "disease": "Healthy",
        "is_healthy": True,
        "description": "Rice leaf blade is healthy without diamond blast spots or bacterial blight streaks.",
        "symptoms": ["Vibrant upright green leaf blade"],
        "possible_causes": ["Balanced nitrogen and water management"],
        "prevention_methods": ["Use Leaf Color Chart (LCC) for nitrogen timing"],
        "cultural_controls": ["Alternate wetting and drying where suited"],
        "ipm_recommendations": ["Preserve natural spider/mirid bug predators"],
        "treatment_options": ["No treatment required."],
        "suitable_practices": ["Recommended spacing and seed treatment"],
        "sources": ["ICAR-NRRI Rice Cultivation Guide"],
    },
    "Wheat___Yellow_Rust": {
        "crop": "Wheat",
        "disease": "Yellow (Stripe) Rust",
        "is_healthy": False,
        "description": "Cool-weather fungal rust caused by Puccinia striiformis producing yellow-orange pustules arranged in linear stripes.",
        "symptoms": ["Bright yellow pustules arranged in narrow parallel stripes along leaf veins"],
        "possible_causes": ["Wind-borne spores under cool (10-18°C), moist conditions"],
        "prevention_methods": ["Sow regionally recommended rust-resistant wheat varieties"],
        "cultural_controls": ["Eliminate volunteer wheat plants and green bridges over summer"],
        "ipm_recommendations": ["Monitor northern/foothill fields closely from January to March"],
        "treatment_options": ["Alert local agriculture extension officer immediately upon stripe rust appearance for approved control advice"],
        "suitable_practices": ["Timely sowing and diversified varietal deployment"],
        "sources": ["ICAR-Indian Institute of Wheat & Barley Research (IIWBR)"],
    },
    "Wheat___healthy": {
        "crop": "Wheat",
        "disease": "Healthy",
        "is_healthy": True,
        "description": "Wheat foliage shows clean green blades without rust stripes or powdery mildew.",
        "symptoms": ["Healthy uniform flag and lower leaves"],
        "possible_causes": ["Resistant cultivar and timely agronomic care"],
        "prevention_methods": ["Continue scouting flag leaves at heading"],
        "cultural_controls": ["Timely irrigation at CRI and flowering stages"],
        "ipm_recommendations": ["Monitor aphid thresholds on earheads"],
        "treatment_options": ["No treatment required."],
        "suitable_practices": ["Zero-tillage residue retention where appropriate"],
        "sources": ["ICAR-IIWBR Wheat Production Manual"],
    },
    "Cotton___Bacterial_Blight": {
        "crop": "Cotton",
        "disease": "Bacterial Blight",
        "is_healthy": False,
        "description": "Angular leaf spot caused by Xanthomonas citri pv. malvacearum creating water-soaked angular lesions bounded by leaf veins.",
        "symptoms": ["Dark green water-soaked angular spots turning brown/black bounded by small veins", "Blackening along major leaf veins (vein blight)"],
        "possible_causes": ["Infected acid-delinted/undelinted seed and driving rain splash"],
        "prevention_methods": ["Plant resistant Bt/non-Bt cotton hybrids and acid-delinted certified seed", "Rotate away from cotton"],
        "cultural_controls": ["Destroy infected cotton stalks after final picking", "Avoid overhead irrigation"],
        "ipm_recommendations": ["Scout lower canopy after heavy summer rains"],
        "treatment_options": ["Consult ICAR-CICR / state extension officer for approved bactericide options"],
        "suitable_practices": ["Good drainage and balanced potash nutrition"],
        "sources": ["ICAR-Central Institute for Cotton Research (CICR)"],
    },
    "Cotton___healthy": {
        "crop": "Cotton",
        "disease": "Healthy",
        "is_healthy": True,
        "description": "Cotton foliage is healthy without angular bacterial blight spots.",
        "symptoms": ["Clean palmate green cotton leaves"],
        "possible_causes": ["Clean certified seed and balanced pest management"],
        "prevention_methods": ["Monitor sucking pests (jassids/whiteflies) using sticky traps"],
        "cultural_controls": ["Maintain weed-free field bunds"],
        "ipm_recommendations": ["Follow ETL-based IPM thresholds"],
        "treatment_options": ["No treatment required."],
        "suitable_practices": ["Spacing and ridge-furrow moisture conservation"],
        "sources": ["ICAR-CICR Best Practices"],
    },
}


def _normalize_lang(lang: str | None) -> str:
    if not lang:
        return "en"
    code = lang.split(",")[0].split(";")[0].strip().split("-")[0].lower()
    return code if code in {"en", "hi", "mr"} else "en"


_ACTIVE_LABELS_CACHE: dict[str, tuple[int, set[str]]] = {}


def get_active_model_labels(metadata_path: Path | None = None) -> set[str] | None:
    """Read active trained class labels dynamically (mtime-cached) from model_metadata.json."""
    path = metadata_path or Path(settings.model_metadata_path)
    if not path.exists():
        return None
    try:
        stat = path.stat()
        cache_key = str(path.resolve())
        cached = _ACTIVE_LABELS_CACHE.get(cache_key)
        if cached and cached[0] == stat.st_mtime_ns:
            return cached[1]
        data = json.loads(path.read_text(encoding="utf-8"))
        labels = data.get("labels")
        if isinstance(labels, list) and labels:
            parsed = {str(lbl) for lbl in labels}
            _ACTIVE_LABELS_CACHE[cache_key] = (stat.st_mtime_ns, parsed)
            return parsed
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    return None


def normalize_lang(lang: str | None) -> str:
    """Extract canonical supported language code ('en', 'hi', or 'mr')."""
    if not lang:
        return "en"
    code = lang.split(",")[0].split(";")[0].strip().split("-")[0].lower()
    return code if code in {"en", "hi", "mr"} else "en"


def get_recommendation(
    label: str,
    lang: str = "en",
    active_labels: set[str] | None = None,
) -> dict | None:
    """Return structured verified agricultural guidance for a canonical disease label."""
    entry = RECOMMENDATION_KB.get(label)
    if entry is None:
        return None
    norm_lang = normalize_lang(lang)
    merged = dict(entry)
    if norm_lang != "en":
        overlay = RECOMMENDATION_TRANSLATIONS.get(norm_lang, {}).get(label)
        if overlay:
            merged.update(overlay)
    disclaimer = MEDICAL_AGRI_DISCLAIMER_I18N.get(norm_lang, MEDICAL_AGRI_DISCLAIMER)
    resolved_active = active_labels if active_labels is not None else get_active_model_labels()
    is_supported = True if resolved_active is None else (label in resolved_active)
    return {
        "label": label,
        **merged,
        "disclaimer": disclaimer,
        "is_supported": is_supported,
        "status": "active" if is_supported else "coming_soon",
    }


def list_all_diseases(
    lang: str = "en",
    active_only: bool = False,
    active_labels: set[str] | None = None,
) -> list[dict]:
    """Return supported disease recommendation entries with active/coming_soon status."""
    resolved_active = active_labels if active_labels is not None else get_active_model_labels()
    results: list[dict] = []
    for label in RECOMMENDATION_KB:
        rec = get_recommendation(label, lang=lang, active_labels=resolved_active)
        if rec is None:
            continue
        if active_only and not rec["is_supported"]:
            continue
        results.append(rec)
    return results


def list_supported_crops(
    lang: str = "en",
    active_only: bool = False,
    active_labels: set[str] | None = None,
) -> list[dict]:
    """Group supported diseases by crop name, flagged against active trained weights."""
    norm_lang = normalize_lang(lang)
    resolved_active = active_labels if active_labels is not None else get_active_model_labels()
    grouped: dict[str, dict] = {}
    for label, data in RECOMMENDATION_KB.items():
        overlay = (
            RECOMMENDATION_TRANSLATIONS.get(norm_lang, {}).get(label, {})
            if norm_lang != "en"
            else {}
        )
        crop = overlay.get("crop", data["crop"])
        disease = overlay.get("disease", data["disease"])
        label_active = True if resolved_active is None else (label in resolved_active)
        if active_only and not label_active:
            continue
        bucket = grouped.setdefault(crop, {"diseases": [], "is_supported": False})
        bucket["diseases"].append(disease)
        bucket["is_supported"] = bucket["is_supported"] or label_active
    return [
        {
            "crop": crop,
            "disease_count": len(info["diseases"]),
            "diseases": info["diseases"],
            "is_supported": info["is_supported"],
            "status": "active" if info["is_supported"] else "coming_soon",
        }
        for crop, info in grouped.items()
    ]
