# how gojo's infinity helped me store tree-shaped memories

*5 min read*

try drawing a family tree where everyone has 8 kids.

you = 1 dot. your kids = 8 dots. grandkids = 64. great-grandkids = 512. great-great-grandkids = 4,096.

now try fitting all 4,096 names around the outside of one piece of paper. you can't. there's no room.

that's the exact problem AI memory runs into, and gojo from jujutsu kaisen accidentally gives you the fix.

a couple nights ago i remembered how gojo's *infinity* works and tried building that idea into `kiban-omega` (a small memory database i'm writing in rust). here is how it works from scratch, plus the three ways it broke on me, explained as simply as i can.

---

## the problem with flat maps

when an AI remembers something, it turns that sentence into a dot on a map. similar memories land near each other. so searching memory just means finding the closest dots to your question.

normal AI databases assume the map is **flat**, like a regular sheet of paper.

on a flat sheet of paper, if you draw a circle twice as wide, the outer ring only gets twice as big. that's way too small for a tree that gets 8x bigger every single row. by row 4, you're trying to cram 4,096 dots onto a tiny ring.

the usual workaround is to give every dot hundreds of extra numbers so they have more directions to spread out (most AIs use 768 numbers for one memory). it works, except now every memory is huge and slow to search.

so what if the map itself just gave you more room the further out you go?

---

## trick 1: gojo's infinity (a stretchy circle that never runs out of room)

in jujutsu kaisen, gojo doesn't block a punch. he cuts the space left in half, over and over:
- halfway there
- three quarters of the way
- seven eighths of the way
- fifteen sixteenths of the way

normally, you'd still reach him. the twist in gojo's power is that **every half-step takes the exact same effort**, because the space gets stretchier the closer you get to the edge.

so you can walk forever and never hit the wall. infinite space, stuffed inside one small circle you could draw on a napkin.

and something cool happens to the outer ring of a stretchy circle like this:

| steps from the middle | room on a flat map | room on a stretchy map |
|---|---:|---:|
| 1 | 6 | 7 |
| 2 | 13 | 23 |
| 3 | 19 | 63 |
| 4 | 25 | 172 |

a flat map only adds a tiny bit of room (`+6`) each step. a stretchy map almost **triples** its room every single step.

now our giant family tree fits with zero squishing:
- big, general rules live in the middle (like *"user likes rust"*), close to everything
- thousands of tiny, specific notes live near the edge, where there is tons of room

(math people call this a "hyperbolic" map. in a famous 2017 paper, just 5 to 10 numbers on a stretchy map beat 200 numbers on a flat map. in my own tests, 64 numbers did the job.)

---

## trick 2: the one-extra-number shortcut

here's the catch. measuring distance on a stretchy map normally uses ugly, slow math. way too slow to run millions of times a second.

my database was already super fast at one simple thing: checking how much two memories point in the **same direction** (multiply matching numbers and add them up). computers are built to do that insanely fast.

so i stole a shortcut: **give every memory one extra number: how deep it is** (small in the middle, big near the edge).

now scoring how far a memory is from your question takes just two steps:
1. multiply both depths together (`my depth x its depth`)
2. subtract how much they point the same way (or add, if they point opposite ways)

smaller score means closer.

let's test it with tiny numbers you can do in your head (in the real code, the depth number comes from a curve so everything stays exact, same idea):

suppose your question is near the middle (`depth = 2`). now compare two memories sitting near the edge (`depth = 5`), one on your side of the tree and one on the opposite side:
- start with `2 x 5 = 10`
- **same side of the tree:** `10 - 4 = 6` (close!)
- **opposite side of the tree:** `10 + 4 = 14` (more than 2x farther!)

both memories are equally deep, yet the one on the other side scores way worse.

best part: checking how much they point the same way is the exact fast loop my database already had. so by storing **one extra number** per memory and doing **one subtraction**, my flat-map database suddenly knew how to search a stretchy map.

on that 4,681-dot tree from the start (on my linux laptop):
- checking every full-size memory took `32` millionths of a second
- shrinking the numbers down + double-checking the top 50 winners took **`26.5` millionths of a second**, and 95 out of 100 times, the true closest answers landed in the top 10

---

## bonus: skipping almost the whole tree

in a family tree, to get from you to your cousin, you go *up* to your grandparents and back *down*.

a stretchy map does that automatically. paths between different branches bend toward the middle, so unrelated branches stay really far apart.

that makes a simple bubble trick work way better than on a flat map.

draw a bubble around each group of memories (just save the middle of the bubble and how wide it is). suppose a bubble's middle is `10` steps away from your question, and the bubble is `3` steps wide. then even the closest memory inside it is at least `10 - 3 = 7` steps away.

if you already found 10 memories closer than `5`, you don't even open that bubble. you skip the whole group.

when i wanted the *guaranteed* closest answer (not a guess) on that 4,681-dot tree:
- on a flat map, i still had to check **1 out of every 4** memories (`25.1%`)
- on the stretchy map, i only had to check **1 out of every 8** (`12.5%`, **`12.7` millionths of a second**, **100% exact**)

half the work, with no extra search map to build.

---

## the three ways it broke on me

the second i tested real numbers, three things blew up:

**1. tiny rounding mistakes explode near the edge.**
near the edge, both numbers in our subtraction get huge: `100 - 99 = 1`. to save memory, my database shrinks numbers down slightly. if that `99` rounds down by just `1%` to `98`, suddenly `100 - 98 = 2`. a tiny 1% error just doubled the distance. fix: don't let dots get *too* close to the edge, and double-check the top 50 winners using the exact full-size numbers.

**2. sorting by depth didn't skip anything.**
my first lazy shortcut was: *"only check memories at the same depth as my question."* it ended up checking **`98.4%`** of the database lol. why? because almost every dot in a tree (4,096 out of 4,681) sits in the bottom row, all at the exact same depth. you have to skip by branch bubbles, not rows.

**3. normal AI models flatten the whole thing.**
almost every off-the-shelf AI text model puts every memory at the **exact same distance from the middle**, like pinning every dot onto one single ring.

remember our shortcut: multiply the depths, then subtract the direction match. if every memory has the exact same depth, that first number is identical for everyone, so the stretchy map turns right back into a boring flat map.

it only shines when you tell the database how general or specific each memory is (its depth). once you do, you also get a cool **"zoom"** button: search *only* big general rules near the middle, or *only* tiny specific notes near the edge.

---

## how it lives in kiban-omega

because of #3, i made it optional in `kiban-omega`. if you just have normal flat AI memories, it stays turned off and uses `0` extra memory. if you have tree-shaped memories, you pass in a depth and search with a zoom range.

if you want to read the actual rust code (self-contained, no external math libraries), it's in `src/vector/hyperbolic.rs`:

https://github.com/aetosdios27/kiban-omega

thanks for reading ^^
