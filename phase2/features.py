"""Exact Phase One feature engineering, without future labels."""
from pyspark.sql import functions as F

features=['visits90','visits30','visitsPrior60','recencyDays','spend90','avgPurchase','missingAmountFraction','branchesVisited','stampAdds90','pointsEarned90','redemptions90','feedbackCount90','avgRating','ratingMissing','tenureDays','visitTrend','relativeRecency','cafeType','barberType','pointsMode','rewardTarget','churnHorizonDays']
HORIZONS = {'CAFE':30,'BARBERSHOP':60,'RESTAURANT':45}
EVENT_SCHEMA = 'id long, customerId long, cafeId long, locationId long, createdAt date, source string, kind string, purchaseAmount double, pointsDelta double, rating double'
CUSTOMER_SCHEMA = 'customerId long, cafeId long, joinLocationId long, createdAt date'
BUSINESS_SCHEMA = 'cafeId long, businessType string, loyaltyMode string, rewardTarget int, pointsPerHundred int, churnHorizonDays int'

def build_features(events, customers, businesses, as_of):
    cutoff=F.to_date(F.lit(as_of))
    historical=events.filter((F.col('createdAt')<=cutoff)&(F.datediff(cutoff,'createdAt')<90))
    visits=historical.filter(F.col('kind').isin('ADD','PURCHASE'))
    keys=['cafeId','customerId']
    base=customers.join(F.broadcast(businesses),'cafeId')
    # Each visit is a distinct day with a purchase/stamp ADD, not a redemption.
    agg=visits.withColumn('ageDays',F.datediff(cutoff,'createdAt')).groupBy(*keys).agg(
        F.countDistinct('createdAt').alias('visits90'),
        F.countDistinct(F.when(F.col('ageDays')<30,F.col('createdAt'))).alias('visits30'),
        F.countDistinct(F.when(F.col('ageDays')>=30,F.col('createdAt'))).alias('visitsPrior60'),
        F.min('ageDays').alias('recencyDays'),F.sum('purchaseAmount').alias('spend90'),
        F.avg('purchaseAmount').alias('avgPurchase'),F.count('purchaseAmount').alias('knownAmounts'),
        F.count('*').alias('purchaseEvents'),F.countDistinct('locationId').alias('branchesVisited'),
        F.sum(F.when(F.col('kind')=='ADD',1).otherwise(0)).alias('stampAdds90'),
        F.sum(F.when(F.col('kind')=='PURCHASE',F.coalesce('pointsDelta',F.lit(0.))).otherwise(0.)).alias('pointsEarned90'))
    eng=historical.groupBy(*keys).agg(F.sum(F.when(F.col('kind').isin('REDEEM','REDEMPTION'),1).otherwise(0)).alias('redemptions90'),F.sum(F.when(F.col('kind')=='FEEDBACK',1).otherwise(0)).alias('feedbackCount90'),F.avg('rating').alias('avgRating'))
    snap=base.join(agg,keys,'inner').join(eng,keys,'left').fillna(0,subset=['redemptions90','feedbackCount90'])
    snap=snap.withColumn('tenureDays',F.datediff(cutoff,'createdAt')).withColumn('visitTrend',(F.col('visits30')+0.5)/(F.col('visitsPrior60')/2+0.5)).withColumn('relativeRecency',F.col('recencyDays')/F.col('churnHorizonDays')).withColumn('missingAmountFraction',1-F.col('knownAmounts')/F.col('purchaseEvents')).withColumn('ratingMissing',F.col('avgRating').isNull().cast('double')).withColumn('cafeType',(F.col('businessType')=='CAFE').cast('double')).withColumn('barberType',(F.col('businessType')=='BARBERSHOP').cast('double')).withColumn('pointsMode',(F.col('loyaltyMode')=='POINTS').cast('double'))
    return snap.select(*keys,'businessType',*features)
