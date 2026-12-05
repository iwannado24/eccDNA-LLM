"""Shared, directly labeled colors for the main figures."""
MATERIAL_COLORS = ("#0072B2", "#56A8CC", "#E69F00", "#B4519A", "#009E73", "#544AA0")
MATERIAL_LINES = ("-", (0,(7,3)), (0,(4,2)), (0,(5,2,1,2)), (0,(1,2)), (0,(7,2,2,2)))
MODEL_COLORS = {"Conventional baseline": "#687684",
                "Convolutional baselines": "#B77613",
                "DNA foundation models": "#0072B2"}
CALLER_PALETTE = ("#167C76", "#31699E", "#B77613")
INTERSECTION_COLORS = ("#99BDD8", "#186296")

# Per-model colors. Keep close colors within the same model family.
MODEL_SERIES = {"4merLR":"#687684", "CNN":"#9F5A13", "DeepBind":"#D29421",
                "PlantCaduceus":"#0072B2", "Caduceus-Ph":"#284369",
                "NT-v2":"#3195AA", "DNABERT-2":"#6555A2"}
MODEL_LINESTYLES = {"4merLR":(0,(3,2)), "CNN":"-", "DeepBind":(0,(5,2)),
                    "PlantCaduceus":"-", "Caduceus-Ph":(0,(5,2)),
                    "NT-v2":(0,(2,2)), "DNABERT-2":(0,(5,2,1,2))}
