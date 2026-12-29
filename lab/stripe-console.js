// Console billing with Stripe: which plan a payment or subscription means for a customer's organization.
// Only the customer Console is billed this way; the staff Lab has no payment gate.
'use strict';

/** Subscription states that mean the customer no longer pays, so the organization goes back to the free plan. */
const ENDED = new Set(['canceled', 'unpaid', 'incomplete_expired']);

/** The price id on a checkout session: from its line items when Stripe sent them, else from its metadata. */
function priceIdOfSession(session) {
  return session?.line_items?.data?.[0]?.price?.id || session?.metadata?.price_id || null;
}

/**
 * The plan an organization should have after a subscription event, or null to leave it as it is.
 * priceToPlan maps Stripe price ids (STRIPE_PRICE_FLASH, _PRO, _ULTRA) to plans.
 */
function planForSubscription(sub, priceToPlan, deleted = false) {
  if (deleted || ENDED.has(sub?.status)) return 'free';
  if (!['active', 'trialing', 'past_due'].includes(sub?.status)) return null; // incomplete: wait for payment
  const priceId = sub?.items?.data?.[0]?.price?.id;
  return (priceId && priceToPlan[priceId]) || null; // an unknown price changes nothing
}

module.exports = { ENDED, priceIdOfSession, planForSubscription };
