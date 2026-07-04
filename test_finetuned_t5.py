
from utils.transformer_refiner import TransformerRefiner

refiner = TransformerRefiner()

samples = [

    "mistates",
    "mating",
    "serrings",
    "ansver",
    "Engiish:",
    "fogether"

]

for s in samples:

    corrected = refiner.refine(s)

    print(f"INPUT  : {s}")

    print(f"OUTPUT : {corrected}")

    print("-" * 50)

