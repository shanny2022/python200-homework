# Week 8 Project

## Supabase setup

The Supabase project responds, and its base URL and publishable key are saved in the ignored local `.env`. The Data API did not find `weather_raw` or `weather_enriched` in the public schema. Creating or verifying both tables in the dashboard is still pending.

## AWS cost analysis

Both estimates use on-demand pricing in US East (N. Virginia). The figures below come from AWS's regional price lists.

- **Scenario A — $1.66 per month for compute.** One shared Linux `t3.micro` runs for 160 hours at $0.0104 per hour. AWS lists this instance with 2 vCPUs and 1 GiB of RAM.
- **Scenario B — $2,389.59 per month.** The Linux `p3.2xlarge` costs $2,233.80 for 730 hours at $3.06 per hour. A Single-AZ PostgreSQL `db.m5.large` costs $129.94 for 730 hours, plus $2.30 for 20 GB of gp3 storage. S3 Standard adds $23.55 for 1,024 GB at $0.023 per GB-month (1 TB using the calculator’s binary units). EBS, data transfer, S3 requests, and taxes are outside these estimates.

The GPU alone accounts for about 94% of Scenario B's monthly cost. At $3.06 per hour, the same GPU instance would cost $12.24 for a four-hour job. A GPU makes sense when it speeds up a training job enough to justify its hourly price. Leaving it on continuously makes sense only when the workload needs that capacity throughout the month.

AWS price lists by service. [EC2](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonEC2/current/us-east-1/index.json), [RDS](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonRDS/current/us-east-1/index.json), [S3](https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonS3/current/us-east-1/index.json).

## Video

Pending recording and upload. Show the project overview, both weather tables, the Project URL with all keys hidden, and the two completed estimates in the AWS Pricing Calculator. Aim for three minutes and explain which cost stood out to you.
