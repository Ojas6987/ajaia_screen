# Task 1: Exploratory Analysis Plan

## 1A. Key Questions

Everything provided so far is a set of one-way percentage cuts on data I have not yet touched. These are the questions
I would want answered in the first working session, before deciding what the analysis actually becomes.

**1. Which of the reported differences are independent, and which are collinear?**

The summary statistics show basic percentages against a single variable at a time. Several of them are likely
measuring the same underlying cause. Medicaid patients show the highest no-show rate at 33%, but Medicaid patients
also plausibly wait longer for appointments, and lead time over 28 days sits at 34% on its own. If that is what is
happening, the real finding is that long lead times drive no-shows and Medicaid patients disproportionately get long
lead times — which points at scheduling capacity, not at the patients. The same logic applies to New Patient at 31%
(long lead times, no prior history) and to Monday at 29% (weekend booking gaps, different department mix).

Cross-tabulating the main cuts against each other separates the drivers from the proxies, and it decides what the rest
of the analysis is about. It also covers the appointment-type question directly: whether patients skip the less
consequential visits is really whether the New Patient and Telehealth gaps hold up once lead time and history are
accounted for.

**2. Who are the patients not opening their SMS reminders?**

72% of delivered SMS reminders get opened, and the group that does not open them no-shows at 41%. Before drawing any
conclusion about the reminders themselves, I want a profile of the non-opening group. Are they concentrated in
particular zip codes? Do they skew toward a specific insurance type, language, or age band? Did they list SMS as their
communication preference at all, or is the system texting patients who asked for email or phone? Is there a channel
mismatch — did the same patient engage with an email reminder while ignoring the text?

The distinction matters. If non-openers are simply being contacted on the wrong channel, that is a fixable routing
problem. If they are a genuinely disengaged population, the 41% reflects who they are rather than what the reminder
did, and sending more texts will not move it. Same question applies to the 35% for patients who received no reminder
at all — I would want to know why those patients were not contacted, since a missing phone number or a same-day
front-desk booking would explain most of that gap on its own.

**3. Who are the repeat no-showers?**

8% of patients account for 38% of all no-shows, which is the most concentrated signal in the brief. I would profile
that group directly: insurance type, department, typical lead time, appointment type, age, distance from clinic, how
long they have been registered. Understanding who they are is the fastest route to understanding the problem, since
more than a third of it sits with them.

**4. What share of appointments come from patients with no prior history?**

The mirror image of the question above. New Patient appointments run 31% and by definition have no prior visits to
look at, so for a meaningful share of volume the most informative thing about a patient does not exist. I need the
actual percentage, and I would want to see how their rate compares once lead time and department are held constant.
This determines whether the problem splits into two populations that need to be looked at separately.

**5. Is the day-of-week effect real, and can it be steered?**

Monday 29% against Thursday 16% is a wide spread. First question is whether it survives the cross-tabulation in point
1 — Monday may just be carrying longer lead times and a different mix of departments. If it holds up, the follow-up is
whether patients can be routed toward the lower-risk days and times at booking, which would be a scheduling change
rather than an outreach cost.

I would also look at time of day, which is not in the summary statistics at all despite `scheduled_time` being
available. Early-morning and late-afternoon slots usually behave differently and that is a cheap thing to check.

---

## 1B. Exploration Code

Assumption: the data lives in the client's warehouse, so in practice these are SQL pulls feeding pandas. At 500k
appointments the full table fits in memory, so I am writing the aggregation in pandas for readability; anything that
needs to run repeatedly would move back into SQL.

```python
import pandas as pd
import numpy as np

appts = pd.read_parquet("appointments.parquet")
patients = pd.read_parquet("patients.parquet")
comms = pd.read_parquet("communications.parquet")

df = appts.merge(patients, on="patient_id", how="left", validate="m:1")
df["no_show"] = (df.status == "No-Show").astype(int)

# Cancellations are excluded rather than counted as no-shows: a cancellation gives the
# clinic notice, an absence does not.
attended = df[df.status.isin(["Completed", "No-Show"])].copy()
```

### Block 1 — How often do the repeat no-show patients actually come in?

8% of patients carry 38% of no-shows, which is the most concentrated signal in the brief. Before profiling that group
I want to know how many appointments they have, because a patient with twenty visits is mechanically more likely to
reach two no-shows than a patient with two. If the flagged group turns out to be mostly high-utilization patients, the
headline is partly an artifact of visit volume rather than a behavioral pattern.

```python
pt = (attended.groupby("patient_id")
              .agg(n_appts=("appointment_id", "count"),
                   n_noshow=("no_show", "sum"),
                   mean_lead=("lead_time_days", "mean"),
                   n_depts=("department", "nunique"))
              .reset_index())
pt["noshow_rate"] = pt.n_noshow / pt.n_appts
pt["repeat"] = pt.n_noshow >= 2

# Volume and no-show behavior, flagged group against everyone else.
print(pt.groupby("repeat").n_appts.describe())          # mean, min, max, quartiles
print(pt.groupby("repeat").noshow_rate.describe())
print(pt.groupby("repeat").agg(patients=("patient_id", "size"),
                               noshows=("n_noshow", "sum"),
                               appts=("n_appts", "sum")))

# Does the flag still separate patients who visit a comparable number of times?
pt["appt_bucket"] = pd.cut(pt.n_appts, [0, 1, 2, 4, 8, np.inf],
                           labels=["1", "2", "3-4", "5-8", "9+"])
print(pt.groupby("appt_bucket").agg(share_repeat=("repeat", "mean"),
                                    mean_rate=("noshow_rate", "mean"),
                                    n=("patient_id", "size")))
```

The last cut decides how to read the group. If the share hitting 2+ no-shows rises steeply with appointment count
while the underlying no-show *rate* stays flat, the concentration is exposure. If the rate itself climbs, missing
appointments is a persistent trait and prior history is the strongest thing available to build on.

**What this lets the client decide now.** The counts alone size the intervention. If the
flagged group is roughly 40,000 patients holding a disproportionate share of appointment volume, operations knows
immediately whether a manual outreach list is feasible or whether it needs to be narrowed further. The
appointment-count distribution also tells them where to attach the intervention: if these patients average eight
visits a year, every one of those visits is a touchpoint where the front desk can confirm the next appointment in
person, which costs nothing and does not require a model. If they average two, there is no such touchpoint and
outreach has to be remote.

### Block 2 — Who are they?

```python
pt = pt.merge(patients, on="patient_id", how="left")
pt["age_band"] = pd.cut(pt.age, [0, 25, 40, 55, 70, 120])
pt["tenure_yrs"] = ((pd.Timestamp("today")
                     - pd.to_datetime(pt.registration_date)).dt.days / 365).round(1)

for d in ["insurance_type", "preferred_language", "communication_preference", "age_band"]:
    print(pd.crosstab(pt[d], pt.repeat, normalize="columns").round(3))

print(pt.groupby("repeat").agg(mean_appts=("n_appts", "mean"),
                               mean_lead=("mean_lead", "mean"),
                               mean_depts=("n_depts", "mean"),
                               mean_age=("age", "mean"),
                               mean_tenure=("tenure_yrs", "mean")))

# Geography: which zips are over-represented, and what volume sits in each.
zip_mix = (pt.groupby("zip_code")
             .agg(n_patients=("patient_id", "size"),
                  share_repeat=("repeat", "mean"),
                  noshows=("n_noshow", "sum"))
             .query("n_patients >= 50")
             .sort_values("share_repeat", ascending=False))
print(zip_mix.head(15))

# Appointment-level context: department, type, timing, provider concentration.
flagged = attended.merge(pt[["patient_id", "repeat"]], on="patient_id")
flagged["dow"] = pd.to_datetime(flagged.scheduled_date).dt.day_name()
flagged["hour"] = pd.to_datetime(flagged.scheduled_time, format="%H:%M:%S").dt.hour

for d in ["department", "appointment_type", "dow", "hour"]:
    print(pd.crosstab(flagged[d], flagged.repeat, normalize="columns").round(3))
print(flagged.groupby("repeat").lead_time_days.describe())
print(flagged.groupby("repeat").provider_id.nunique())

# Do they cancel, or do they simply not turn up?
cancel_mix = (df.merge(pt[["patient_id", "repeat"]], on="patient_id")
                .groupby("repeat").status.value_counts(normalize=True).unstack().round(3))
print(cancel_mix)

# Reminder engagement by channel, for this group specifically.
c = comms.merge(pt[["patient_id", "repeat"]], on="patient_id", how="inner")
print(c.groupby(["repeat", "channel"]).agg(sent=("communication_id", "size"),
                                           delivered=("delivered", "mean"),
                                           opened=("opened", "mean")).round(3))

# Are they being contacted on the channel they asked for?
c = c.merge(patients[["patient_id", "communication_preference"]], on="patient_id")
c["on_preferred"] = (c.channel.str.replace(" Push", "", regex=False)
                     == c.communication_preference)
print(c.groupby("repeat").on_preferred.mean())
```

Looking for whether the group is defined by circumstance or by behavior. If they are overwhelmingly Medicaid with long
average lead times, the finding folds into the collinearity question and the answer is scheduling capacity, not
patient outreach. If they are spread evenly across insurance, department, and lead time, it is a genuine patient-level
pattern that stands on its own.

**What this lets the client decide now.** Every dimension here maps to an action
operations can take before any model exists:

- **Channel and delivery.** If the flagged group has a materially lower delivery rate, or
is being contacted off their stated preference at a higher rate than everyone else, that is a routing fix with no
analytics dependency — correct the contact record and send on the preferred channel. The per-channel open rates say
which channel to move them to.
- **Language.** If Spanish or Other is over-represented, reminder content and any call
script needs translating. That is a content change, not a targeting change, and it can ship immediately.
- **Age.** A concentration in a particular band changes the medium. A group skewing
older suggests phone outreach over app push; a younger skew suggests the reverse. It also flags whether transport or
mobility is worth asking the client about.
- **Geography.** Zip codes with both high patient volume and a high share of repeat
no-shows are the candidates for a transport or telehealth offer. Telehealth already runs at 14% against the 22%
average, so converting appointments in the worst zips is a concrete, testable pilot.
- **Timing and department.** If the group's appointments cluster in particular slots or
departments, those are the places to trial confirmation calls or shorter booking windows first, rather than rolling
anything out network-wide.
- **Cancel versus no-show behavior.** If the flagged group cancels at a normal rate and
simply fails to appear, they are not disengaged from the clinic and a reminder is plausibly useful. If they never
cancel and never appear, they have stopped engaging entirely and the intervention is a re-activation call, not a
reminder.

### Block 3 — Which of the headline differences survive conditioning?

The summary statistics are one-way cuts, so several of them are likely measuring the same cause. Medicaid sits at 33%
and lead time over 28 days sits at 34%; if Medicaid patients disproportionately get long waits, those are one finding,
not two. Same question for New Patient at 31% and for Monday at 29%.

The approach is to hold one condition fixed and check whether the other still separates.

```python
attended["dow"] = pd.to_datetime(attended.scheduled_date).dt.day_name()
attended["hour"] = pd.to_datetime(attended.scheduled_time, format="%H:%M:%S").dt.hour

def ns(mask, label=""):
    sub = attended[mask]
    print(f"{label:<40} rate={sub.no_show.mean():.3f}  n={len(sub):,}")

# Conditions worth reusing.
medicaid   = attended.insurance_type == "Medicaid"
commercial = attended.insurance_type == "Commercial"
new_pt     = attended.appointment_type == "New Patient"
follow_up  = attended.appointment_type == "Follow-Up"
monday     = attended.dow == "Monday"
thursday   = attended.dow == "Thursday"

lead = {"<3 days":  attended.lead_time_days < 3,
        "3-13":     attended.lead_time_days.between(3, 13),
        "14-28":    attended.lead_time_days.between(14, 28),
        ">28 days": attended.lead_time_days > 28}

# 1. Insurance gap, overall and then within each lead-time band.
ns(medicaid, "Medicaid, all")
ns(commercial, "Commercial, all")
for name, m in lead.items():
    ns(medicaid & m,   f"Medicaid | lead {name}")
    ns(commercial & m, f"Commercial | lead {name}")

# 2. The mechanism: is the wait itself different by insurance?
print(attended.groupby("insurance_type").lead_time_days.describe())

# 3. New Patient gap, within lead-time bands.
for name, m in lead.items():
    ns(new_pt & m,    f"New Patient | lead {name}")
    ns(follow_up & m, f"Follow-Up   | lead {name}")

# 4. Monday effect: longer waits, different department mix, or real?
print(attended.groupby("dow").lead_time_days.mean())
print(pd.crosstab(attended.dow, attended.department, normalize="index").round(3))
for name, m in lead.items():
    ns(monday & m,   f"Monday   | lead {name}")
    ns(thursday & m, f"Thursday | lead {name}")

# 5. Time of day is absent from the brief entirely, and scheduled_time is available.
print(attended.groupby("hour").no_show.agg(["mean", "size"]).round(3))
```

Printing the row count next to each rate keeps the thin slices visible — a two-way cut on 500k appointments still
produces small corners, and a dramatic rate on a few hundred rows is not a finding.

Reading the output: if the Medicaid-versus-Commercial gap narrows sharply inside each lead-time band, the insurance
effect is largely a scheduling effect wearing a demographic label, and step 2 shows the mechanism directly. If the gap
holds at similar width in every band, insurance is carrying something independent. Same logic for New Patient and for
Monday.

If several dimensions survive together, a logistic regression summarizes which hold up jointly rather than pairwise:

```python
import statsmodels.formula.api as smf

m = smf.logit("no_show ~ C(insurance_type) + C(appointment_type) + C(dow) "
              "+ C(department) + lead_time_days + age", data=attended).fit()
print(m.summary())
```

**What this lets the client decide now.** This block determines what the engagement is
actually about. If long lead times are the dominant driver and the insurance and appointment-type gaps largely
dissolve into it, the highest-value intervention is a scheduling change — shorten booking windows, hold near-term
slots back, or add a confirmation step for anything booked more than four weeks out. That is a policy decision
operations can start on immediately and it costs nothing per patient.

It also changes how the findings get reported. "Medicaid patients no-show at 33%" is a statement about patients that
invites the wrong response. "Appointments booked more than four weeks out no-show at 34%, and Medicaid patients wait
longest for appointments" is a statement about the scheduling system, points at a fix the network controls, and is the
version I would put in front of the VP.

### Block 4 — Who is not opening their SMS reminders?

72% of delivered SMS reminders get opened, and the group that does not open them no-shows at 41%. That gap is only
actionable once I know who the non-openers are, so this block profiles them the same way Block 2 profiled the repeat
no-show group, and compares them directly against the patients who do open.

```python
sms = comms[comms.channel == "SMS"].merge(
    attended[["appointment_id", "patient_id", "no_show", "lead_time_days",
              "department", "appointment_type"]],
    on="appointment_id", how="inner")

# Patient-level open behavior across all their SMS reminders.
sms_pt = (sms.groupby("patient_id")
             .agg(n_sms=("communication_id", "size"),
                  delivered_rate=("delivered", "mean"),
                  open_rate=("opened", "mean"),
                  noshow_rate=("no_show", "mean"))
             .reset_index()
             .merge(patients, on="patient_id", how="left"))

# Restrict to patients with enough reminders for the open rate to mean anything.
sms_pt = sms_pt[sms_pt.n_sms >= 3]
sms_pt["opener"] = sms_pt.open_rate >= 0.5

print(sms_pt.groupby("opener").agg(patients=("patient_id", "size"),
                                   mean_sms=("n_sms", "mean"),
                                   delivered=("delivered_rate", "mean"),
                                   noshow=("noshow_rate", "mean"),
                                   mean_age=("age", "mean")).round(3))

# The question that matters most: did they ask to be contacted some other way?
print(pd.crosstab(sms_pt.communication_preference, sms_pt.opener, normalize="columns").round(3))

# Same demographic profile as Block 2, openers against non-openers.
sms_pt["age_band"] = pd.cut(sms_pt.age, [0, 25, 40, 55, 70, 120])
for d in ["insurance_type", "preferred_language", "age_band"]:
    print(pd.crosstab(sms_pt[d], sms_pt.opener, normalize="columns").round(3))

zips = (sms_pt.groupby("zip_code")
              .agg(n=("patient_id", "size"), share_nonopener=("opener", lambda x: 1 - x.mean()))
              .query("n >= 50").sort_values("share_nonopener", ascending=False))
print(zips.head(15))

# Do the non-openers engage on any other channel?
other = (comms[comms.channel.isin(["Email", "App Push"])]
         .groupby("patient_id").opened.mean().rename("other_open"))
merged = sms_pt.merge(other, on="patient_id", how="left")
print(merged.groupby("opener").other_open.agg(["mean", "count"]).round(3))

# Delivery failure is a different problem from non-opening — separate the two.
print(sms_pt.groupby("opener").delivered_rate.describe())

# And the patients receiving no reminder at all: why not?
no_rem = attended[~attended.appointment_id.isin(comms.appointment_id)]
print(len(no_rem) / len(attended), no_rem.no_show.mean())
print(no_rem.lead_time_days.describe())
print(no_rem.communication_preference.value_counts(normalize=True).round(3))
```

Two distinctions the code is built around. First, non-delivery and non-opening are different failures with different
fixes — a bad phone number is a data problem, an ignored text is an engagement problem — so `delivered_rate` is
tracked separately rather than folded into the open rate. Second, patients with only one or two SMS reminders have an
open rate of 0, 0.5, or 1 by construction, which is why the frame is filtered to three or more before anyone is
labelled.

The cross-channel check is the one I care about most. If non-openers open their emails or app pushes at a normal rate,
they are not disengaged patients, they are patients being reached on the wrong channel. That is a very different
conclusion from the one the summary statistics imply.

**What this lets the client decide now.** Several fixes here need no model at all:

- **Channel routing.** If a meaningful share of non-openers listed Email, Phone, or App as
their preference and the system texted them anyway, switching them onto their stated channel is a configuration
change. This is the single cheapest intervention available and it can ship in days.
- **Contact data cleanup.** A low delivery rate concentrated in the non-opener group means
stale phone numbers. The fix is a verification prompt at check-in, not outreach.
- **Language.** If Spanish or Other is over-represented among non-openers, the reminders
may simply be going out in English. Translating the template is a content change with network-wide reach.
- **Age and channel fit.** An older skew argues for phone calls over SMS for that segment;
a younger skew argues for app push. Either way it is a segment-level default, not a per-patient prediction.
- **The no-reminder group.** If most of those 35% are short-lead-time bookings made at the
front desk, the gap is a booking-pattern artifact rather than evidence that reminders work, and the fix is to make
sure same-day and next-day bookings trigger a reminder at all.

The comparison against openers is what keeps these conclusions honest. If openers and non-openers look identical on
insurance, language, age, and geography, then opening is mostly measuring engagement and there is little to target. If
they differ sharply on communication preference or delivery rate, the 41% is substantially a reachability problem,
which the network can fix directly.

## 1C. Hypotheses

Three claims I would carry into the analysis, each with what I expect to see and what would reject it. I would test
the third one first, because the business case for the whole engagement rests on it.

### H1. Long lead times cause no-shows through forgetting — but only partly

**Claim.** The 34% rate above 28 days is driven by three mechanisms the single number
cannot separate: patients forget; circumstances change over five weeks (childcare, work, transport); and the urgency
that prompted the booking fades as symptoms resolve. Only the first is fixable by reminders.

**What I expect.** Among long-lead-time appointments where the patient opened the reminder,
the no-show rate drops substantially toward the network average. That would put the weight on forgetting.

**What would reject it.** If long-lead-time patients who opened the reminder still no-show
well above average, forgetting is not the mechanism and the reminder budget is being spent on the wrong problem. The
answer would then be shorter booking windows and a confirmation step rather than more messages.

This is the most useful test in the plan, because the two outcomes point at completely different interventions at
completely different costs.

### H2. The appointment-type gap is mostly lead time and history, except for Telehealth

**Claim.** New Patient at 31% is high because those patients have no prior visits and, by
definition, long waits — not because being new causes absence. Telehealth at 14% is low for a different and more
interesting reason: attending costs the patient nothing. No travel, no parking, no time off work.

**What I expect.** The New Patient gap compresses substantially inside a fixed lead-time
band, while the Telehealth advantage survives every control — it should hold up even among repeat no-showers and
long-lead bookings.

**What would reject it.** New Patient staying elevated within lead-time bands would mean
something about first visits matters independently. A Telehealth advantage that disappears once patient mix is
controlled would mean Telehealth is simply selected by reliable patients, and converting appointments to it would not
transfer the benefit.

If Telehealth holds, this stops being an analysis finding and becomes an intervention: convert high-risk appointments
to Telehealth wherever it is clinically appropriate.

### H3. The 35% no-reminder rate is selection, not evidence that reminders work

**Claim.** Patients who received no reminder are not a random sample. They are
disproportionately same-day and next-day bookings made at the front desk, patients with no valid phone number, and
patients with no contact preference on file.

**What I expect.** The no-reminder group skews heavily toward short lead times — and short
lead time is the *lowest*-risk band in the entire brief at 11%. A group that should look low-risk showing 35% is
difficult to explain by the absence of a text and easy to explain by stale contact data and disengagement.

**What would reject it.** If the no-reminder group has a lead-time distribution comparable
to everyone else and normal contact data, then the reminder itself is doing real work and the straightforward reading
holds.

I would test this first. The conclusion these statistics invite is "send more reminders," and that is where the
intervention budget will go by default. If the 35% is largely composition, the money belongs in contact-data cleanup
and in making sure short-lead bookings trigger a reminder at all.

---

# Task 2: Predictive Model Design

## 2A. Feature Engineering

### Scoring point, and why it decides the feature set

Before listing features I have to fix when the model runs, because roughly a third of the available signal does not
exist at booking time. Whether a reminder was delivered and opened is known 48 hours before the appointment; it is not
known the moment the appointment is created. Using it in a booking-time model is leakage.

The two scoring points trade against each other. Scoring at booking gives the longest runway to intervene but strips
out every communications feature. Scoring 48–72 hours out makes those features legitimate but leaves no time to change
the appointment itself, and the model ends up largely predicting engagement.

**I would build both, sharing a feature library:**

- **Score A, at booking.** Appointment, patient, history, and geography features only.
Drives scheduling decisions — slot placement, booking-window limits, whether to offer Telehealth.
- **Score B, 48 hours out.** Everything in Score A plus reminder delivery and engagement.
Drives the daily outreach list the operations team works from.

The rest of this section marks each feature block with the score it belongs to.

### 1. Appointment characteristics (Score A and B)

| Feature | Construction | Why |
|---|---|---|
| `lead_time_days` | Direct field | Strongest one-way signal in the brief: 11% under 3 days against 34% over 28. Kept continuous; trees find their own cut points. |
| `lead_time_bucket` | <3 / 3–13 / 14–28 / >28 | Interpretable version for the stakeholder-facing analysis and for interaction terms. |
| `appointment_type` | Direct field | 31% New Patient against 14% Telehealth. Telehealth is likely low because attending costs the patient nothing. |
| `department` | Direct field | Specialty mix drives both cost and behavior; also captures how far in advance each specialty books. |
| `day_of_week` | From `scheduled_date` | Monday 29% against Thursday 16% is the widest gap in the brief. |
| `time_block` | Early AM (before 9), Morning (9–12), Afternoon (12–4), Late (after 4) | Absent from the summary statistics entirely despite `scheduled_time` being available. First-slot and end-of-day appointments behave differently — one requires arriving before work, the other competes with leaving it. |
| `booking_dow`, `booking_hour` | From `created_at` | A Friday-evening booking made online is a different act from a Tuesday-morning one made at the front desk. Proxies for booking channel, which is not in the schema. |
| `is_month_end` | From `scheduled_date` | Rough proxy for pay-cycle pressure, relevant for Self-Pay and copay-bearing plans. |

### 2. Patient history (Score A and B)

This is the block I would expect to carry the model, and it is missing from the schema as given — it has to be
constructed by aggregating each patient's prior appointments. **All of it must be computed strictly from appointments
occurring before the one being scored**, or the model reads its own future.

| Feature | Construction | Why |
|---|---|---|
| `prior_appts` | Count of completed + no-show appointments before this one | Exposure denominator; without it, prior counts just measure utilization. |
| `prior_noshows` | Count of prior no-shows | 8% of patients hold 38% of no-shows. |
| `prior_noshow_rate` | `prior_noshows / prior_appts`, smoothed toward the network rate for low counts | The rate matters more than the count, but a 1-for-1 patient should not read as 100%. Beta smoothing handles the small-denominator problem. |
| `last_appt_was_noshow` | Boolean | Recency usually beats cumulative count. A no-show last month predicts differently from one eleven months ago. |
| `days_since_last_appt` | Date difference | Long gaps signal drift away from the practice. |
| `prior_cancels` | Count | A patient who cancels is engaged and giving notice. Distinguishes forgetful-but-engaged from quietly-disengaged, which need different interventions. |
| `tenure_days` | `scheduled_date − registration_date` | New registrants behave differently from long-standing patients. |
| `n_departments_seen` | Distinct prior departments | Proxy for care complexity and for how embedded the patient is in the network. |
| `has_no_history` | Boolean | Explicit flag rather than imputing zeros. New Patient appointments have none of the above by definition, and telling the model those patients have a clean record is actively wrong. |

### 3. Patient attributes (Score A and B)

| Feature | Construction | Why |
|---|---|---|
| `age`, `age_band` | Direct | Non-linear — younger adults and the very old miss appointments for different reasons (competing obligations versus mobility). |
| `preferred_language` | Direct | Signals whether reminder content is even legible to the patient. |
| `communication_preference` | Direct | Available at booking, unlike actual message engagement. |
| `insurance_type` | Direct | 33% Medicaid against 17% Commercial. Included with a caveat below. |
| `distance_to_clinic_km` | Haversine between patient zip centroid and clinic zip centroid, from a public ZCTA centroid file | This is what "near the office or not" should be. Continuous, comparable across the network, and a plausible causal driver — travel burden. County is too coarse to be useful when the whole network sits in one or two counties. |
| `zip_noshow_rate` | Target encoding on `zip_code`, computed out-of-fold on training data only | Captures neighborhood-level effects — transport access, employment patterns — that distance alone misses. Must be out-of-fold or it leaks the label directly. |

**Note on `insurance_type`.** It is predictive and I would include it in the ranking model,
on the condition that the score is used only to allocate outreach. Directing more help toward the patients most likely
to miss care is the appropriate use. If the score were ever used to overbook, deprioritize, or require prepayment,
insurance and `zip_noshow_rate` would need to come out, because both act as proxies for socioeconomic status and the
effect would fall hardest on Medicaid patients. I would want that written into how the model is deployed rather than
left as an assumption.

### 4. Provider and slot context (Score A and B)

| Feature | Construction | Why |
|---|---|---|
| `provider_noshow_rate` | Historical rate per `provider_id`, computed on a prior time window only | Across 120 providers there will be real spread. Some of it is patient mix, some is providers who chronically run late and train their patients out of showing up. Must be computed on an earlier period, never on the rows being trained. |
| `provider_volume` | Prior-period appointment count | Stabilizes the rate above; low-volume providers need shrinkage toward the network mean. |
| `dept_lead_time_median` | Prior-period median by department | Separates "this appointment has a long lead time" from "this department always books far out," which are different signals. |

### 5. Reminder engagement — Score B only

Every feature here is leakage in a booking-time model. In the 48-hour model they are legitimate and probably decisive.

| Feature | Construction | Why |
|---|---|---|
| `reminder_sent` | Any row in `communications` for this appointment | 35% no-show when no reminder was sent. Note the caveat below. |
| `reminder_delivered` | `delivered` flag | Non-delivery is a data-quality problem — a stale phone number — and is a different failure from a message that arrived and was ignored. |
| `reminder_opened` | `opened` flag | 41% no-show among non-openers. Null for Phone, so it needs a three-state encoding rather than a boolean. |
| `hours_before_appt` | `scheduled_datetime − sent_at` | More informative than the raw send time. A text 36 hours out and one 2 hours out are different interventions. |
| `n_reminders`, `n_channels` | Counts per appointment | Captures escalation — whether the network already tried harder for this patient. |
| `sent_on_preferred_channel` | `channel` matched against `communication_preference` | Directly tests whether non-opening is a routing failure rather than disengagement. |
| `prior_open_rate` | Patient's historical open rate across prior appointments | **This one is available at booking**, so it belongs in Score A too. It carries most of the engagement signal without the timing problem. |

**Caveat on `reminder_sent`.** The 35% figure is confounded. Patients who receive no
reminder are disproportionately same-day bookings, patients with no valid phone number, and patients with no contact
preference on file. Short lead time is the *lowest*-risk band at 11%, so a group that should look low-risk showing 35%
points at contact-data quality rather than at the absence of a text. The feature stays in the model because it is
predictive, but I would not let anyone read its importance score as evidence that reminders cause attendance.

### 6. Interactions worth constructing explicitly

Gradient-boosted trees find interactions on their own, but these are worth building directly because they are the ones
the client will ask about:

- `lead_time × prior_noshow_rate` — does a long booking window hurt reliable patients as
much as unreliable ones?
- `lead_time × reminder_opened` — the discriminating test from H1. If opening a reminder
closes the long-lead gap, the mechanism is forgetting and reminders are the right fix. If it does not, the fix is
shorter booking windows.
- `appointment_type × distance` — Telehealth should be insensitive to distance, which is
a useful internal consistency check on the distance feature.
- `preferred_language × sent_on_preferred_channel` — isolates patients failed by both
content and routing.

### 7. Features requiring data the client has not provided

Called out explicitly, roughly in order of expected value:

| Data needed | Feature it enables | Why it matters |
|---|---|---|
| Reminder message language | `sent_in_preferred_language` | The `communications` table records channel but not language. If Spanish-preference patients receive English reminders, that is a large and immediately fixable effect, and right now it is invisible. |
| `cancelled_at` timestamp | `late_cancel` flag; cleaner label | Cannot currently separate a cancellation 10 days out from one 30 minutes before. Across 120 providers, front-desk practice on late cancellations will vary, which puts site-correlated noise in the outcome. |
| Copay / patient balance | `outstanding_balance`, `copay_amount` | Financial friction is a well-established driver and plausibly explains part of the Medicaid gap that lead time does not. |
| Booking channel (online / phone / in-person / staff-scheduled) | `booking_channel` | Currently proxied crudely by `created_at` hour. Self-scheduled appointments reflect stronger intent than staff-rescheduled ones. |
| Appointment history of reschedules | `n_reschedules` | A twice-moved appointment is a different risk from a stable one; the schema keeps no reschedule trail. |
| Weather forecast for appointment date | `precip_forecast`, `temp` | Cheap to join from a public API, meaningful for elderly and long-distance patients. |
| Provider punctuality / clinic wait times | `avg_wait_minutes` | Would separate genuine provider effects from patient-mix effects in `provider_noshow_rate`. |
| Transport access / vehicle ownership at the block-group level | Census join on zip | Sharpens `distance_to_clinic_km`, which currently treats a 15km drive and a 15km bus trip identically. |

### Summary

Roughly 35 features across six blocks, of which patient history is likely to dominate and none of which requires data
the client cannot produce. The single most important design decision is not any individual feature but the split
between the booking-time and 48-hour models — it determines what is leakage and what is signal, and it maps directly
onto the two different interventions the operations team can actually run.

---

## 2B. Model Selection

### Approach: gradient-boosted trees

**LightGBM as the primary model**, one instance per scoring point (booking-time and
48-hour), sharing the feature library from 2A.

Why it fits:

- The data is mixed-type tabular with a moderate number of features, which is the regime
where gradient boosting is consistently the strongest choice.
- Categorical fields — department, appointment type, insurance, language, day of week —
are handled natively without one-hot expansion.
- Missing history is handled without imputation. A large share of appointments come from
patients with no prior visits, and trees can route missing values down their own branch rather than having a zero
substituted, which would tell the model those patients have a clean record.
- The relationships are non-linear and interactive in ways the client will want to see.
Lead time almost certainly matters more for patients with prior no-shows than for reliable ones, and boosting finds
that without it being specified.
- Feature importance and SHAP values give operations a per-patient reason alongside the
score, which matters because a staff member calling a patient needs to know why they were flagged.

### Alternatives considered

**Logistic regression** — I would build this first as a baseline, not as a throwaway. It
produces well-calibrated probabilities and coefficients that translate into odds ratios a VP of Operations can read
directly. If boosting only beats it by a point or two of AUC, that is worth knowing before recommending the more
complex system.

**Random Forest** — reasonable and much less tuning-sensitive, but generally a step behind
boosting on this kind of data because it averages independent trees rather than correcting residuals. I would
recommend it over LightGBM only if the client needs something their own team can maintain with minimal ML expertise.

**k-Nearest Neighbours** — the underlying intuition is sound, that patients resembling each
other behave similarly. In practice it fits poorly here. Most features are categorical, and once one-hot encoded,
Euclidean distance treats Cardiology-versus-Telehealth as exactly as different as Cardiology-versus-Orthopedics. It
also scales badly to per-appointment inference across 500k rows and produces poorly calibrated probabilities, which
matters because the deployment depends on ranking and thresholds. Boosting captures the same intuition while learning
which similarities actually matter.

**Neural network (MLP)** — no. There is no representation to learn that the features do not
already encode explicitly, the dataset is not large enough to justify the capacity, and it would overfit while giving
up the interpretability that makes the output usable by non-technical staff.

**Naive rule baseline** — every model above gets benchmarked against "2+ prior no-shows in
the last 12 months," which is one line of SQL and captures a meaningful share of no-show volume on its own. If the
model cannot clearly beat it, the model does not deserve to be deployed.

### Class imbalance

**At 22% positives this is not an imbalanced problem, and I would not resample.** Severe
imbalance means fraud detection well under 1%. Here there are roughly 110,000 no-shows in the training data, which is
ample signal for any of the models above.

Resampling would actively hurt. Oversampling to 50/50 inflates every predicted probability, and the deployment depends
on ranking patients and setting a threshold — so it would mean distorting the probabilities on purpose and then
recalibrating to undo the damage. SMOTE is a particularly poor fit: interpolating between two patients yields an
insurance type of 0.5 and a department that is 30% Cardiology, which is not a patient.

Instead: train on the natural distribution; if the minority class turns out underweighted, adjust the loss with
`scale_pos_weight` rather than fabricating rows; evaluate with PR-AUC and precision-at-K, since the real damage from
imbalance is metric choice, not training; and check calibration on a reliability curve, because the operations
threshold is meaningless if predicted probabilities do not match observed frequencies. Resampling would be worth
revisiting below roughly 5% positives, or if a segment the client cares about became too thin to learn.

### Validation

Two structural requirements, both of which would inflate results if ignored:

**Time-based split, not random.** Train on the first nine months, validate on the last
three. In deployment the model always predicts forward, so backward-looking validation overstates performance — and
any feature built from patient history would otherwise be computed partly from appointments occurring after the one
being scored.

**Group by patient.** The same patient appears across many appointments. On a random split
their appointments land on both sides, and the model memorises individual patients rather than learning transferable
patterns. `GroupKFold` on `patient_id` for hyperparameter tuning, with the final number taken from the time-based
holdout.

Beyond the split itself:

- **Segment-level performance**, not just aggregate AUC. The model must work for new
patients with no history, which is the hardest and largest segment. A strong overall number hiding poor performance
there would be a failure in deployment.
- **Stability across time.** Performance checked month by month on the holdout rather than
pooled, to catch drift — Telehealth share is likely growing and runs at a materially lower no-show rate.
- **Comparison against the naive rule** on the same holdout, using the same metric.

---

## 2C. Evaluation and Deployment

### Metrics

Accuracy is not usable here. With a 22% base rate, a model that predicts "will attend" for every appointment scores
78% and is worthless. The metrics that matter:

| Metric | Why |
|---|---|
| **PR-AUC** | The headline number. Focuses on the minority class and is not inflated by the large, easy-to-predict negative majority. This is what I would compare models on. |
| **Precision at K** | The metric that matches how the system is actually used. Operations can only work a fixed number of patients per day, so what matters is what share of the top K flagged appointments genuinely no-show. Reported at whatever K matches their real capacity. |
| **Recall at K** | The other half of the same picture — what share of total no-shows the daily list captures. Precision and recall at K together describe the practical trade-off better than either alone. |
| **ROC-AUC** | Reported for comparability and for tracking over time, but not used as the primary criterion. It is the standard number people expect to see. |
| **Calibration** | A reliability curve on the holdout. If the model says 40% it should be wrong 60% of the time, or the cost-based threshold below has no meaning. |
| **Segment breakdowns** | All of the above computed separately for patients with no prior history, since that segment is both the hardest and a large share of volume. |

### Decision threshold

The threshold is a business decision, not a statistical one, and it should be set by cost rather than by a default 0.5
cutoff.

The framing: a false negative costs the value of an empty slot. A false positive costs one unnecessary outreach action
— a text is a few cents, a staff phone call is several minutes of labour. Those are very different numbers, which
means the optimal threshold is different for each intervention type and should be set per-channel rather than once
network-wide.

The approach is to sweep thresholds across the holdout, and at each one compute expected no-shows prevented against
outreach cost incurred, choosing the point that maximises net value. That produces a defensible number rather than an
arbitrary one.

**What I need from the client to do this properly:**

- The true cost of a no-show, broken out by department. The $4.2M figure implies roughly
$38 per no-show, which looks low for a missed specialist slot — I would want to know whether that is contribution
margin or gross revenue, and whether it nets out slots that were backfilled.
- The cost per outreach action by channel — SMS, email, staff phone call.
- The expected success rate of each intervention. This is the number nobody has, and it is
the one the whole business case rests on, which is why the pilot below is designed to measure it.
- Daily outreach capacity in patients per day, which may bind harder than any threshold.

If capacity is the binding constraint — say the team can make 200 calls a day against roughly 450 daily no-shows —
then this is a ranking problem, not a threshold problem. The team works the top 200 by score and the threshold is
whatever falls out of that. I would confirm which regime applies before tuning anything.

**Interim answer, before those numbers arrive:** a tiered threshold rather than a single
cutoff. Highest-scoring appointments get a staff phone call, the middle band gets an extra SMS closer to the
appointment, and the low band gets the standard reminder only. This matches spend to risk without requiring a precise
cost figure up front, and it degrades gracefully if the estimates are wrong.

### Deployed system

**Architecture.** Appointment bookings and reminder events stream in from the scheduling
system. Two scoring paths, matching the split in 2A:

- **At booking**, scored immediately. Feeds scheduling decisions — whether to offer a
nearer slot, cap the booking window, or suggest Telehealth for a high-risk long-lead appointment.
- **Hourly batch scoring**, refreshing appointments in the next 72-hour window as reminder
delivery and open events arrive. This produces the daily work list.

Hourly is the right cadence rather than real-time. Nothing in the feature set changes faster than that, and the
operations team works in shifts, not in milliseconds.

**Who uses it and how.** Front-office staff open a dashboard each morning showing
tomorrow's and the following day's appointments ranked by risk, cut off at their daily capacity. Each row shows the
appointment details, the risk score, and the top contributing factors from SHAP — long booking window, two prior
no-shows, reminder undelivered — so the caller knows why the patient was flagged and what to say. Actions are logged
in the dashboard, which creates the intervention record needed to measure effectiveness later.

**Interventions follow the EDA, not just the score.** The exploratory work determines what
the action should be:

- Reminder undelivered → verify the phone number at the next contact rather than sending
another text into a dead number.
- Contacted off their stated preference → fix the channel routing, which is a
configuration change and does not require calling anyone.
- Long lead time with no confirmation → confirmation call, which is where the score adds
the most value.
- High-risk appointment in a distant zip code → offer Telehealth where clinically
appropriate.

**Measuring whether it works.** A randomised holdout from day one: roughly 10% of
high-scoring appointments receive standard treatment only. Without it, the network can measure that no-shows fell but
not whether the system caused it, and seasonal drift or the growing Telehealth share would be enough to muddy the
picture. The holdout is what turns the pilot into a real effectiveness estimate, and it directly supplies the
intervention success rate that the threshold calculation above is missing.

**Monitoring after launch.** Weekly PR-AUC and precision-at-K on realised outcomes;
feature drift on the main inputs; the realised no-show rate inside the treated group against the holdout; and a
fairness check comparing flag rates and precision across insurance type and language, to confirm the score is
directing help toward patients rather than sorting them.

**Retraining** quarterly on a rolling window, or sooner if drift monitoring trips.

---

# Reducing Patient No-Shows: Proposed Approach

**To:** VP of Operations
**From:** Ojas Vashishtha, Ajaia
**Re:** Findings from your summary data and recommended next steps

---

## What the data tells us

**The problem is concentrated.** Eight percent of your patients account for nearly four in
ten missed appointments. That is a specific, identifiable group — far easier to help than a network-wide behavioral
issue.

**Booking distance is the strongest driver.** Appointments booked more than four weeks out
are missed at roughly three times the rate of those booked within three days. Medicaid patients and new patients also
show higher rates, but before treating that as a fact about those patients, we need to check whether they are simply
waiting longer for appointments. If they are, the problem is scheduling capacity — something you control directly.

**The reminder numbers need a second look.** They appear to say "send more reminders":
patients who received none missed 35% of appointments against 22% overall. But that group is mostly people who booked
at the front desk for the next day, or whose phone number is out of date — and same-day bookings are your *most*
reliable appointments. A group that should look low-risk is showing a high rate, which points at bad contact data
rather than missing text messages. This matters because it determines where the budget goes.

## What we propose to build

A system that scores every appointment for the likelihood it will be missed, so your team can act before the slot goes
empty. It works at two moments:

- **At booking**, flagging high-risk appointments while there is still time to offer a
nearer date, suggest a virtual visit, or add a confirmation step.
- **Two days out**, re-scoring with the latest information to produce a daily, ranked
outreach list.

Each flagged appointment shows its reason — booked six weeks out, two prior missed visits, reminder never delivered —
so staff know what to say.

## How your team would use it

Each morning, front-office staff open a dashboard showing the next two days ranked by risk, cut off at however many
patients they can realistically reach. The action depends on the reason:

- Reminder never delivered → confirm the phone number at the next visit
- Patient asked for email but is being texted → correct the contact method
- Booked far out, unconfirmed → short confirmation call
- High risk, lives far away → offer a virtual visit where clinically appropriate

Some of these need no model at all. If patients are being contacted on channels they never requested, that is a
settings fix your team can make in days.

## What business impact to expect

We can predict which appointments are at risk with good accuracy. What nobody yet knows is how often outreach actually
changes a patient's behavior — that number has never been measured at your network, and the entire business case rests
on it.

So we build the measurement in. During the pilot, a small randomly chosen share of high-risk patients receives your
current standard treatment while the rest receive the new outreach. Comparing the two gives you a real savings figure
rather than a projection. We expect meaningful improvement, and the concentration in that 8% is the reason for
confidence — but we would rather give you a measured number in three months than an impressive one today.

Separately, several fixes pay off regardless of the model: correcting outdated contact information, sending reminders
in the patient's preferred language and channel, and shortening booking windows where capacity allows.

## What we need from you

- **Data access** to the three tables, covering at least twelve months. Two additions would
materially help: when a cancellation was made, and what language each reminder was sent in — the latter is not
currently recorded and may explain part of the problem by itself.
- **Cost figures from finance.** What a missed appointment actually costs, by department.
The $4.2M estimate implies about $38 each, which seems low for a specialist slot, and the real number changes which
interventions are worth running.
- **Your outreach capacity** in patients per day. If the answer is 200, we build a system
that ranks the top 200.
- **Agreement on the pilot**, which is what turns this from a program you hope is working
into one you can prove is working.
- **One point of principle.** This score should direct additional support toward patients,
not be used to overbook, deprioritize, or require prepayment. Several strong predictors are tied to insurance and
neighborhood, and used the wrong way the system would penalize your most vulnerable patients.

**Next step:** with data access and cost figures, we can deliver initial findings and a
recommended intervention plan within two weeks.

---

# Task 4: AI Workflow Note

I used Claude throughout, mainly as a thinking partner and as a drafting tool. The pattern was consistent: I would
state my analytical approach, the model would surface options and push back, and I would decide what survived. That
produced more raw material than the submission contains — I cut the analysis-plan questions from nine to five and the
hypotheses from five to three, repeatedly pulled the scope back to exploration when the drafting drifted into model
design, and rewrote the conditioning code in the boolean-mask style I would actually use in a notebook. It was
genuinely useful on two technical calls I would not have reached as quickly under time pressure: the leakage split
between booking-time and 48-hour scoring, and the argument against resampling at a 22% base rate. I evaluated both,
agreed with both, and can defend both. On code and prose it mostly saved typing, which let me spend my time on what
belonged in the submission rather than on how it was worded. The framing that runs through all four tasks — that the
summary statistics are one-way cuts hiding a shared cause, and that Medicaid's 33% is likely a lead-time effect — was
mine, and every prioritisation decision was mine.
