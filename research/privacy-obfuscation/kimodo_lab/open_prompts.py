"""Open-set motions: 40 diverse prompts (no props needed) for testing disguises beyond KTH's six actions.

Each key is the class name used as the utility target; each value completes "A person ...". Chosen to span
locomotion, sport, dance, combat, chores, gestures, acrobatics and affect, so a disguise that only keeps coarse
motion energy cannot tell them apart.
"""

OPEN = {
    # locomotion variants
    "sneak": "sneaks forward on tiptoes",
    "march": "marches forward with high knees",
    "skip": "skips forward happily",
    "backwards": "walks backwards carefully",
    "sidestep": "side-steps to the left and then back to the right",
    "stairs": "climbs up a flight of stairs",
    "crawl": "crawls forward on hands and knees",
    "limp": "limps forward holding their right leg",
    # sport
    "basketball": "dribbles a basketball and takes a jump shot",
    "golf": "takes a golf swing",
    "tennis": "hits a tennis forehand and then a backhand",
    "throw": "throws a ball overhand as far as they can",
    "kick": "kicks a football with the right foot",
    "jumpingjacks": "does jumping jacks",
    "squats": "does three squats",
    "pushups": "drops to the floor and does push-ups",
    # dance
    "salsa": "dances salsa",
    "ballet": "does a ballet pirouette",
    "robot": "does the robot dance",
    "hiphop": "dances hip hop in place",
    # combat
    "uppercut": "throws a jab and an uppercut",
    "karatekick": "does a karate front kick and returns to stance",
    "dodge": "ducks and dodges to the side",
    # acrobatics / big moves
    "cartwheel": "does a cartwheel",
    "jumpturn": "jumps up and turns around in the air",
    "falls": "trips, falls to the ground and gets back up",
    # chores / daily
    "sweep": "sweeps the floor with a broom",
    "lift": "bends down, lifts a heavy box and carries it forward",
    "stir": "stirs a pot on a stove",
    "phone": "answers a phone call and paces while talking",
    "sitstand": "sits down on a chair and stands back up",
    "tie": "kneels down to tie their shoelaces",
    # gestures / communication
    "waveboth": "waves goodbye with both hands",
    "point": "points far into the distance",
    "shrug": "shrugs their shoulders",
    "applaud": "applauds enthusiastically",
    "stretch": "stretches their arms over their head and to the sides",
    # affect
    "celebrate": "celebrates a victory with fists in the air",
    "sad": "walks forward slowly and sadly with the head down",
    "angry": "stomps their feet angrily",
}
