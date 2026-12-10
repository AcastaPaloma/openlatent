# OpenLatent: Kuan's talk script (about 5 minutes)

Order: Rachel (intro) → Abigail (CT) → Kuan (slides 2–10, skipping the CT half of slides 5 and 9).
[Brackets] = where to point or what to do. Lines marked *(optional)* can be cut if you're running long (saves about 30 s in total).

---

## Slide 2: Introduction (~40 s)

[Point at the diagram, left to right]

> Thanks, Abigail. Let me zoom out to the bigger picture.
>
> A lot of systems today don't share raw data. They share a processed version of it. The hope is that this version keeps what's useful, like *what* someone is doing, and drops *who* they are.
>
> To check that, researchers point an "attacker" at the data and ask: can it tell who this is? The catch is that this attacker usually never got to study the processed data. That's like testing a disguise on someone who has only ever seen you without it.

[Point at the two bars]

> When we let the attacker study the processed data, the way a real one would, a published method went from catching about 1 in 20 people to nearly 4 in 5.

---

## Slide 3: Background: Measuring Leakage (~30 s)

[Point at the table on the right, but don't read it]

> So the first thing we built is OpenLatent itself, a measuring tool for privacy. You give it data, raw or processed, and it gives you a report card. Each row is one test: can you match the same person twice? Can you guess their age or sex? And is the data still useful, for example for spotting disease?
>
> *(optional)* It's repeatable, and the people we test on are never people the system trained on.

[Point at the four goals along the bottom]

> We had four goals: build the tool, re-check published privacy methods, see whether fancy trained methods beat simple ones (that's Abigail's CT work), and build a new way to anonymise video.

---

## Slide 4: Methodology (~1 min, the most important slide)

[Walk across the four columns]

> Here's our whole approach, left to right.
>
> **One, the data.** Videos of people walking, boxing and so on. Chest CT scans and X-rays. Motion sensors from a phone. And 16 computer-generated people we built ourselves, so we control exactly what makes each one recognisable.
>
> **Two, preparation.** We split everything by person, so nobody shows up in both training and testing. And we turn videos into stick figures by tracking body joints.
>
> **Three, four kinds of privacy method.** [yellow box] The yellow box is the cheap stuff: blur, pixelate, add noise. We call these "floors", because anything clever has to at least beat them. Then there are trained filters for video, the CT adapters Abigail showed you, and [dark purple box] our new idea, Kimodo, which I'll come back to.
>
> **Four, evaluation.** This is the part we care about most. Every method faces at least five fresh attackers, each trained on that method's own output. We check that the data is still useful. And our final test set stays locked until the very end, with the pass/fail rule written down beforehand, so we can't move the goalposts.

---

## Slide 5: Models (~20 s, left half only)

[Point at the left diagram]

> On the left are our trained video filters. The filter edits the clip so that one model can still recognise the action, while a team of attackers can't tell who it is. It's a game of cat and mouse.
>
> *(optional)* We keep swapping in fresh attackers, so the filter can't just learn one attacker's blind spot.
>
> The right side is the CT version Abigail already covered.

---

## Slide 6: Kimodo Re-performance (~35 s)

[Point at the middle stick figure]

> Now our new idea. As Rachel mentioned, even a stick figure can give you away. This one still identifies the person, just from how they move.
>
> So instead of hiding the person, we replace them.

[Run your finger along the pipeline]

> We watch the video and keep only two things: the action, like "boxing", and the path the person moved along. Everything else gets thrown away. Then NVIDIA's motion AI, Kimodo, performs that action from scratch on a neutral body.

[Point at the purple figure]

> It's like describing a dance to a stand-in. The audience still sees the dance, but not the original dancer.

---

## Slide 7: Findings: Video Obfuscation (~30 s)

[Point at the grid of frames on the left]

> So what did we find? Here's one video frame under eight privacy filters. The red tag is how often a retrained attacker still named the person. Blur, pixelation, even a black box over them: still identified almost every time, because their size and the way they move still come through.

[Point at the chart on the right]

> Hollow circles are the usual way of testing. Red dots are an attacker that got to retrain. Every method jumps from "looks private" to "isn't private".
>
> *(optional)* We also re-ran a well-known published method. Their accuracy reproduced, but their privacy didn't.

---

## Slide 8: Findings: Kimodo Re-performance (~30 s)

[Point at the chart, top left. Only the filled star sits inside the box]

> On this chart, further right means the action is kept, and further down means the person is harder to identify. So the goal is the shaded box in the bottom corner. Raw video and stick figures sit up at the top. Kimodo, the filled star, lands right in the box. It was the only method that held up against every attacker we tried.

[Point at the table underneath]

> Our Identity Lab shows why. Body shape is easy to hide once you standardise it, but movement style survives. How you move is the hardest thing to hide, and re-performing the motion is what removes it.
>
> *(optional)* One honest note: the asterisk means we're still double-checking that action number.

---

## Slide 9: Findings: Medical & Wearable Re-audits (~20 s, right half only)

> We saw the same pattern in other kinds of data. Abigail covered CT on the left.

[Point at the wearable chart, top right]

> For phone motion sensors, a published method claimed almost nobody could be identified. A retrained attacker found most people.

[Point at the X-ray chart, bottom right]

> And for chest X-rays, we could still match two scans to the same patient almost perfectly, even after the images were "protected".

---

## Slide 10: Conclusion (~30 s)

> To wrap up, three takeaways.
>
> **One:** a privacy claim is only as strong as the attacker behind it. Always let the attacker learn from the shared data.
>
> **Two:** cheap, simple methods matched most of the fancy ones, so always compare against them.
>
> **Three:** how you move is the hardest thing to hide, and re-performing the motion is what removed it.
>
> This could help with things like fall detection in care homes, and with hospitals sharing data more safely. Next, we're re-checking our video results.
>
> Thank you!
