page_received = element "received" {
    tags "State" "Page"
}
page_skipped = element "skipped" {
    tags "State" "Page"
}
page_rejected = element "rejected" {
    tags "State" "Page"
}
page_failed = element "failed" {
    tags "State" "Page"
}
page_digitized = element "digitized" {
    tags "State" "Page"
}
page_inspected = element "inspected" {
    tags "State" "Page"
}
page_packaged = element "packaged" {
    tags "State" "Page"
}

page_received -> page_skipped "rerun [content hash already packaged] / no work"
page_received -> page_rejected "intake [unreadable, or short side < 1000 px] / UNREADABLE or LOW_RESOLUTION"
page_received -> page_digitized "digitize [layout found] / page turned 180 degrees if upside down"
page_received -> page_failed "digitize [NO_LAYOUT or timeout] / failure recorded, run continues"
page_digitized -> page_inspected "inspect / 13 lead regions scored by 5 members"
page_inspected -> page_packaged "write / temp directory renamed into place"
page_rejected -> page_packaged "write / package with the rejection reason"
page_failed -> page_packaged "write / package with the failure reason"

lead_region = element "region" {
    tags "State" "Lead"
}
lead_scored = element "scored" {
    tags "State" "Lead"
}
lead_accepted = element "accepted" {
    tags "State" "Lead"
}
lead_flagged = element "flagged" {
    tags "State" "Lead"
}
lead_repaired = element "repaired" {
    tags "State" "Lead"
}

lead_region -> lead_scored "inspect [renders] / u = mean of 5 member scores"
lead_region -> lead_flagged "inspect [render fails] / u = +inf"
lead_scored -> lead_accepted "gate [u <= threshold] / bound = q * exp(u) - 0.01 mV"
lead_scored -> lead_flagged "gate [u > threshold] / suspect spans from the error map"
lead_flagged -> lead_repaired "repair [limb lead, two independent accepted leads, bound <= tau] / rebuilt signal"
