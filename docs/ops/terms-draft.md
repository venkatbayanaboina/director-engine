# Director Engine — Terms of Service and Acceptable Use (draft)

> **DRAFT — requires lawyer review (CMP-07).** This is not legal advice and must not be published as-is.
> Bracketed items `[…]` are placeholders to be decided with counsel.

## 1. The service

Director Engine ("the Service") turns text descriptions into editable 3D scenes and AI-generated
video. It is operated by [legal entity, address] ("we"). By creating an account or using the API you
agree to these terms.

## 2. Accounts and API keys

You must be at least [16/18] years old. Keep your password and API keys confidential. You are
responsible for activity under your account and keys. Test keys (`de_test_`) are for development
only.

## 3. AI-generated content disclosure

- Videos produced by the Service are **AI-generated**. Each output carries an invisible watermark
  and, where supported, C2PA Content Credentials that identify it as AI-generated
  (`trainedAlgorithmicMedia`).
- You must not remove or tamper with these labels, or misrepresent outputs as real footage.
- When you publish outputs you must disclose that they are AI-generated where law or the platform
  you publish on requires it (for example under the EU AI Act Art. 50 transparency obligations)
  [counsel: list the jurisdictions].
- In-product disclosure text: "AI-generated video — labelled with C2PA content credentials".

## 4. Acceptable use

You must not use the Service to create:

- sexual content involving minors, in any form
- sexual content without consent, or sexual violence
- deepfakes or likenesses of real people without their documented consent, including fabricated
  statements by public figures
- content that promotes violence against people, glorifies atrocities, or is hate speech
- content that infringes the intellectual property, privacy or publicity rights of others
- content intended to deceive, such as election disinformation or fraud

We moderate prompts automatically (policy version shown at `GET /api/v1/moderation/policy`). We may
also review outputs. We may refuse, remove or report content, and suspend accounts. We report CSAM to
[NCMEC / national authority] as the law requires.

## 5. Model licenses and output restrictions

Some video models have their own license terms that pass through to your outputs.

- **LTX-Video (LTXV) models** are under the [LTX-Video Open Weights License / OpenRAIL-M — confirm
  the version]. It has use-based restrictions, including [placeholder: no illegal, harmful or
  deceptive uses; attribution; revenue thresholds for commercial use]. When an output uses LTXV the
  render record says so, and those restrictions apply to it.
- Other models (e.g. Wan 2.x, Apache-2.0) and the licenses of 3D assets are listed in
  `licenses/register.csv`. [Counsel: decide how the per-render model list is shown to users.]

## 6. Your content and ownership

You keep whatever rights you have in your prompts, uploads and outputs. [Counsel: describe output
ownership given model licenses and local law.] You give us a limited license to host, process and
display your content only to run the Service.

## 7. No training without opt-in

We do **not** use your prompts, scenes, uploads or outputs to train or fine-tune models unless you
opt in (`training_opt_in` in your account settings, default **off**). You can withdraw consent at
any time. Withdrawal applies to future training runs. [Counsel: how withdrawal affects models that
were already trained.]

## 8. Plans, billing and refunds

Plans and quotas are listed at `GET /api/v1/plans`. Paid plans renew monthly. Upgrades take effect
immediately and are prorated. Downgrades and cancellations take effect at the end of the billing
period. Metered API usage is billed per output second. [Counsel: refund policy, taxes, consumer
withdrawal rights in the EU and UK.]

## 9. Privacy and data rights

See the Privacy Policy [link]. You can export all your data (`GET /api/v1/me/export`) and delete your
account (`DELETE /api/v1/me`) at any time. We keep billing records as the law requires.

## 10. Disclaimers and liability

The Service is provided "as is". Generated content may be inaccurate or unexpected.
[Counsel: limitation of liability, indemnity, governing law, dispute resolution.]

## 11. Changes

We may update these terms. We will notify you of material changes [N] days in advance.

---
Version: draft-0 (2026-12-29). Owner: product. Reviewer: **pending (CMP-07)**.
